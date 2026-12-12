import asyncio
from collections import deque
import json
from pathlib import Path
import socket
from typing import Any
import uuid

from fastapi.testclient import TestClient
import pytest

from app import llm, security, worker
from app.main import app

HEADERS = {"X-API-Key": "test-secret-key"}


class FakeRedis:
    """Minimal in-memory async Redis double supporting set/get/rpush/blpop/ping/aclose."""

    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.queues: dict[str, deque[str]] = {}

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self.kv[key] = value
        return True

    async def get(self, key: str) -> str | None:
        return self.kv.get(key)

    async def rpush(self, key: str, value: str) -> int:
        q = self.queues.setdefault(key, deque())
        q.append(value)
        return len(q)

    async def blpop(self, key: str, timeout: int = 1) -> tuple[str, str] | None:
        q = self.queues.get(key)
        if not q:
            return None
        return (key, q.popleft())

    async def ping(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    db_file = (tmp_path / "security_test.db").as_posix()
    monkeypatch.setenv("API_KEY", "test-secret-key")
    monkeypatch.setenv("MODEL", "fake-qwen")
    monkeypatch.setenv("EMBED_MODEL", "fake-embed")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file}")
    monkeypatch.setenv("ALLOW_SQLITE_FOR_TESTS", "1")
    monkeypatch.setenv("NUM_CTX", "4096")


@pytest.mark.parametrize(
    "bad_raw",
    [
        "not valid json at all",
        json.dumps({"wrong_key": []}),
        json.dumps(
            {
                "findings": [
                    {
                        "file": "app.py",
                        "line": 0,  # must be >= 1
                        "severity": "high",
                        "explanation": "valid explanation",
                        "fix": "valid fix",
                    }
                ]
            }
        ),
        json.dumps(
            {
                "findings": [
                    {
                        "file": "app.py",
                        "line": 3,
                        "severity": "urgent",  # invalid enum
                        "explanation": "valid explanation",
                        "fix": "valid fix",
                    }
                ]
            }
        ),
        json.dumps(
            {
                "findings": [
                    {
                        "file": "other_file.py",  # mismatched filename
                        "line": 3,
                        "severity": "high",
                        "explanation": "valid explanation",
                        "fix": "valid fix",
                    }
                ]
            }
        ),
        json.dumps(
            {
                "findings": [
                    {
                        "file": "app.py",
                        "line": 999,  # exceeds max_line=20
                        "severity": "high",
                        "explanation": "valid explanation",
                        "fix": "valid fix",
                    }
                ]
            }
        ),
    ],
)
def test_parse_and_validate_findings_rejects_invalid_payloads(bad_raw: str):
    with pytest.raises(ValueError):
        security.parse_and_validate_findings(
            bad_raw, expected_file="app.py", min_line=1, max_line=20
        )


def test_parse_and_validate_findings_preserves_dot_directory_paths():
    payload = json.dumps(
        {
            "findings": [
                {
                    "file": ".github/workflows/ci.yml",
                    "line": 12,
                    "severity": "low",
                    "explanation": "Workflow uses an unpinned action tag instead of a commit SHA.",
                    "fix": "Pin GitHub Actions to full commit SHAs.",
                },
                {
                    "file": "./.github/workflows/ci.yml",
                    "line": 15,
                    "severity": "low",
                    "explanation": "Hardcoded test password should stay clearly scoped to CI only.",
                    "fix": "Confirm CI credentials are never reused outside ephemeral test services.",
                },
            ]
        }
    )
    findings = security.parse_and_validate_findings(
        payload,
        expected_file=".github/workflows/ci.yml",
        min_line=1,
        max_line=60,
    )
    assert len(findings) == 2
    assert all(f.file == ".github/workflows/ci.yml" for f in findings)


def test_scan_window_retries_on_invalid_output_and_succeeds(
    monkeypatch: pytest.MonkeyPatch,
):
    seen_calls: list[list[dict[str, str]]] = []
    responses = iter(
        [
            # Attempt 1: invalid (missing 'fix' field and invalid severity)
            json.dumps(
                {
                    "findings": [
                        {
                            "file": "vuln.py",
                            "line": 2,
                            "severity": "extreme",
                            "explanation": "eval on user input",
                        }
                    ]
                }
            ),
            # Attempt 2: valid after receiving Pydantic error feedback
            json.dumps(
                {
                    "findings": [
                        {
                            "file": "vuln.py",
                            "line": 2,
                            "severity": "CRITICAL",
                            "explanation": "Using eval() on untrusted input allows arbitrary code execution.",
                            "fix": "Remove eval() and parse structured input safely.",
                        }
                    ]
                }
            ),
        ]
    )

    async def fake_chat_json(messages: list[dict[str, Any]], schema: dict[str, Any] | None = None):
        seen_calls.append(list(messages))
        return next(responses)

    monkeypatch.setattr(llm, "chat_json", fake_chat_json)

    findings, retries_used = asyncio.run(
        security.scan_window_with_retry(
            rel_path="vuln.py",
            numbered_code="1 | def run(x):\n2 |     return eval(x)",
            start_line=1,
            end_line=2,
            max_retries=2,
        )
    )
    assert retries_used == 1
    assert len(findings) == 1
    assert findings[0].severity == "critical"
    assert findings[0].line == 2
    assert "Your output was invalid" in seen_calls[1][-1]["content"]


def test_scan_window_raises_after_exhausting_retries(monkeypatch: pytest.MonkeyPatch):
    async def always_bad(messages: list[dict[str, Any]], schema: dict[str, Any] | None = None):
        return "{broken json"

    monkeypatch.setattr(llm, "chat_json", always_bad)

    with pytest.raises(security.ScanValidationError, match="after 3 attempts"):
        asyncio.run(
            security.scan_window_with_retry(
                rel_path="vuln.py",
                numbered_code="1 | x = 1",
                start_line=1,
                end_line=1,
                max_retries=2,
            )
        )


def test_enqueue_worker_and_status_endpoints_end_to_end(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    repo = tmp_path / "insecure_app"
    repo.mkdir()
    (repo / "db_query.py").write_text(
        "def find_user(conn, name):\n"
        "    return conn.execute(f\"SELECT * FROM users WHERE name = '{name}'\")\n",
        encoding="utf-8",
    )

    fake_redis = FakeRedis()
    monkeypatch.setattr(security, "get_redis", lambda: fake_redis)

    async def fake_embed(texts: list[str], batch_size: int = 16, kind: str = "document"):
        return [[1.0] + [0.0] * 767 for _ in texts]

    attempt = {"n": 0}

    async def fake_chat_json(messages: list[dict[str, Any]], schema: dict[str, Any] | None = None):
        attempt["n"] += 1
        if attempt["n"] == 1:
            return '{"findings": [{"file": "db_query.py", "line": 0}]}'  # invalid -> triggers retry!
        return json.dumps(
            {
                "findings": [
                    {
                        "file": "db_query.py",
                        "line": 2,
                        "severity": "high",
                        "explanation": "SQL query is built with f-string interpolation, enabling SQL injection.",
                        "fix": "Use parameterized queries with bound placeholders instead of f-strings.",
                    }
                ]
            }
        )

    monkeypatch.setattr(llm, "embed_texts", fake_embed)
    monkeypatch.setattr(llm, "chat_json", fake_chat_json)

    with TestClient(app) as client:
        # Unindexed repo returns 404
        missing = client.post("/scan", json={"repo": "unknown"}, headers=HEADERS)
        assert missing.status_code == 404

        # Unknown job UUID returns 404
        unknown_job = client.get(f"/scan/{uuid.uuid4()}", headers=HEADERS)
        assert unknown_job.status_code == 404

        # Index repo, then enqueue scan
        idx = client.post("/index", json={"repo_path": str(repo)}, headers=HEADERS)
        assert idx.status_code == 200

        queued = client.post("/scan", json={"repo": "insecure_app"}, headers=HEADERS)
        assert queued.status_code == 202
        job_id = queued.json()["job_id"]
        assert queued.json()["status"] == "queued"

        # Before worker runs, status endpoint shows queued
        before = client.get(f"/scan/{job_id}", headers=HEADERS)
        assert before.status_code == 200
        assert before.json()["status"] == "queued"

        # Run worker for one job
        processed = asyncio.run(worker.process_one_job(fake_redis))
        assert processed is True

        # Status endpoint now shows completed findings + retry count
        after = client.get(f"/scan/{job_id}", headers=HEADERS)
        assert after.status_code == 200
        body = after.json()
        assert body["status"] == "completed"
        assert body["files_total"] == 1
        assert body["files_scanned"] == 1
        assert body["retries_used"] == 1
        assert len(body["findings"]) == 1
        assert body["findings"][0]["file"] == "db_query.py"
        assert body["findings"][0]["line"] == 2
        assert body["findings"][0]["severity"] == "high"


def _redis_is_reachable() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 6379), timeout=0.3):
            return True
    except OSError:
        return False


@pytest.mark.skipif(
    not _redis_is_reachable(),
    reason="Start codedesk-redis on 127.0.0.1:6379 to run live Redis worker integration test",
)
def test_live_redis_queue_and_worker_roundtrip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    repo = tmp_path / "live_redis_repo"
    repo.mkdir()
    (repo / "cmd.py").write_text(
        "import subprocess\ndef run(user_cmd):\n    subprocess.run(user_cmd, shell=True)\n",
        encoding="utf-8",
    )

    async def fake_chat_json(messages: list[dict[str, Any]], schema: dict[str, Any] | None = None):
        return json.dumps(
            {
                "findings": [
                    {
                        "file": "cmd.py",
                        "line": 3,
                        "severity": "critical",
                        "explanation": "Passing untrusted input to subprocess.run(..., shell=True) enables command injection.",
                        "fix": "Pass an argument list with shell=False and validate allowed arguments.",
                    }
                ]
            }
        )

    monkeypatch.setattr(llm, "chat_json", fake_chat_json)
    # Use Redis DB 15 so running pytest never races with a live local worker on DB 0.
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:6379/15")

    async def run_live():
        await security.close_redis()
        r = security.get_redis()
        try:
            await r.delete(security.QUEUE_KEY)
            job = await security.enqueue_scan_job(
                r, repo="live_redis_repo", repo_root=str(repo)
            )
            assert job.status == "queued"

            did_work = await worker.process_one_job(r, timeout_seconds=2)
            assert did_work is True

            finished = await security.get_scan_job(r, job.job_id)
            assert finished is not None
            assert finished.status == "completed"
            assert len(finished.findings) == 1
            assert finished.findings[0].severity == "critical"
        finally:
            await security.close_redis()

    asyncio.run(run_live())
