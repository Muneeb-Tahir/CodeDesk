"""Stage 6: the whole system runs offline with the deterministic fake model (LLM_BACKEND=fake).

No monkeypatching of the LLM layer here: these tests exercise the real code paths for
indexing, RAG chat, the agent loop, and the queued security scan.
"""

import asyncio
from collections import deque
import json
import math
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest

from app import fake_llm, llm, security, tools, worker
from app.main import app

HEADERS = {"X-API-Key": "test-secret-key"}
DEMO_REPO = Path(__file__).resolve().parent.parent / "examples" / "vulnerable_app"


class FakeRedis:
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.queues: dict[str, deque[str]] = {}

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self.kv[key] = value
        return True

    async def get(self, key: str) -> str | None:
        return self.kv.get(key)

    async def rpush(self, key: str, value: str) -> int:
        self.queues.setdefault(key, deque()).append(value)
        return len(self.queues[key])

    async def blpop(self, key: str, timeout: int = 1) -> tuple[str, str] | None:
        q = self.queues.get(key)
        return (key, q.popleft()) if q else None

    async def aclose(self) -> None:
        return None


def parse_sse(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    current = ""
    for line in raw_body.splitlines():
        if line.startswith("event: "):
            current = line[7:]
        elif line.startswith("data: "):
            events.append((current, json.loads(line[6:])))
    return events


@pytest.fixture(autouse=True)
def fake_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("LLM_BACKEND", "fake")
    monkeypatch.setenv("API_KEY", "test-secret-key")
    monkeypatch.setenv("MODEL", "fake")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'fake.db').as_posix()}")
    monkeypatch.setenv("ALLOW_SQLITE_FOR_TESTS", "1")
    monkeypatch.delenv("ALLOWED_REPO_ROOT", raising=False)


def _cos(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b)) / (
        math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    )


def test_fake_embeddings_are_deterministic_and_meaningful():
    q = fake_llm.embed_one("how is the api key verified with compare_digest", 768)
    assert q == fake_llm.embed_one("how is the api key verified with compare_digest", 768)
    auth = fake_llm.embed_one("def verify_api_key(key): return secrets.compare_digest(key, x)", 768)
    db = fake_llm.embed_one("def connect_postgres(url): return create_engine(url)", 768)
    assert _cos(q, auth) > _cos(q, db)


def test_fake_scanner_rules_find_demo_vulnerabilities():
    code = (DEMO_REPO / "shop.py").read_text(encoding="utf-8")
    numbered = "\n".join(f"{i} | {line}" for i, line in enumerate(code.splitlines(), start=1))
    prompt = f'<untrusted_repository_code file="shop.py" lines="1-30">\n{numbered}\n</untrusted_repository_code>'
    raw = asyncio.run(fake_llm.chat_json([{"role": "user", "content": prompt}]))
    findings = security.parse_and_validate_findings(raw, expected_file="shop.py", min_line=1, max_line=30)
    by_line = {f.line: f.severity for f in findings}
    assert by_line == {7: "medium", 11: "high", 15: "critical", 19: "critical"}


def test_whole_system_runs_offline_with_fake_backend(monkeypatch: pytest.MonkeyPatch):
    fake_redis = FakeRedis()
    monkeypatch.setattr(security, "get_redis", lambda: fake_redis)

    with TestClient(app) as client:
        idx = client.post("/index", json={"repo_path": str(DEMO_REPO)}, headers=HEADERS)
        assert idx.status_code == 200, idx.text
        assert idx.json()["repo"] == "vulnerable_app"

        # 1) Plain chat in deep mode streams a thinking trace
        plain = parse_sse(
            client.post("/chat", json={"message": "hello", "mode": "deep"}, headers=HEADERS).text
        )
        assert [e for e, _ in plain] == [
            "start",
            "thinking",
            "token",
            "token",
            "token",
            "token",
            "done",
        ]

        # 2) RAG chat returns sources and an answer citing one of them
        rag_events = parse_sse(
            client.post(
                "/chat",
                json={"message": "where is the eval calculate function", "repo": "vulnerable_app"},
                headers=HEADERS,
            ).text
        )
        sources = next(d for e, d in rag_events if e == "sources")["sources"]
        answer = "".join(d["text"] for e, d in rag_events if e == "token")
        assert sources and f"[{sources[0]['file_path']}:" in answer

        # 3) Agent calls search_code, then answers with a citation
        agent_events = parse_sse(
            client.post(
                "/chat",
                json={"message": "find calculate eval", "repo": "vulnerable_app", "agent": True},
                headers=HEADERS,
            ).text
        )
        names = [e for e, _ in agent_events]
        assert names[:3] == ["start", "tool_call", "tool_result"]
        assert agent_events[1][1]["tool"] == "search_code"
        assert agent_events[2][1]["ok"] is True
        assert agent_events[-1][1]["steps_used"] == 2
        assert "[" in "".join(d["text"] for e, d in agent_events if e == "token")

        # 4) Queued security scan finds the injected vulnerabilities
        queued = client.post("/scan", json={"repo": "vulnerable_app"}, headers=HEADERS)
        assert queued.status_code == 202
        job_id = queued.json()["job_id"]
        assert asyncio.run(worker.process_one_job(fake_redis)) is True
        job = client.get(f"/scan/{job_id}", headers=HEADERS).json()

    assert job["status"] == "completed"
    assert job["retries_used"] == 0
    assert {(f["file"], f["line"], f["severity"]) for f in job["findings"]} == {
        ("shop.py", 15, "critical"),
        ("shop.py", 19, "critical"),
        ("shop.py", 11, "high"),
        ("shop.py", 7, "medium"),
    }


def test_sandbox_mount_source_translates_container_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    repos = tmp_path / "repos"
    (repos / "shop").mkdir(parents=True)
    monkeypatch.setenv("ALLOWED_REPO_ROOT", str(repos))
    monkeypatch.setenv("SANDBOX_HOST_REPOS_DIR", "/run/desktop/mnt/host/d/code")
    assert tools.sandbox_mount_source(repos / "shop") == "/run/desktop/mnt/host/d/code/shop"

    monkeypatch.delenv("SANDBOX_HOST_REPOS_DIR")
    assert tools.sandbox_mount_source(repos / "shop") == str((repos / "shop").resolve())

    assert (
        tools._normalize_daemon_host_path(
            "D:\\Projects\\My Folder\\codedesk", in_linux_container=True
        )
        == "/run/desktop/mnt/host/d/Projects/My Folder/codedesk"
    )

