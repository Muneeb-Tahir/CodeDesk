import asyncio
import json
from pathlib import Path
import subprocess
from typing import Any

from fastapi.testclient import TestClient
import pytest

from app import llm, tools
from app.main import app

HEADERS = {"X-API-Key": "test-secret-key"}


def parse_sse(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    current_event = ""
    for line in raw_body.splitlines():
        if line.startswith("event: "):
            current_event = line[len("event: ") :]
        elif line.startswith("data: "):
            events.append((current_event, json.loads(line[len("data: ") :])))
    return events


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    db_file = (tmp_path / "agent_test.db").as_posix()
    monkeypatch.setenv("API_KEY", "test-secret-key")
    monkeypatch.setenv("MODEL", "fake-qwen")
    monkeypatch.setenv("EMBED_MODEL", "fake-embed")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file}")
    monkeypatch.setenv("ALLOW_SQLITE_FOR_TESTS", "1")
    monkeypatch.setenv("NUM_CTX", "4096")


@pytest.mark.parametrize(
    "forbidden_path",
    [
        "../outside.py",
        "pkg/../../outside.py",
        "/etc/passwd",
        "C:\\Windows\\win.ini",
        ".env",
        ".env.production",
        "certs/server.key",
        ".git/config",
        ".venv/pyvenv.cfg",
    ],
)
def test_resolve_safe_repo_path_blocks_escapes_and_secrets(
    tmp_path: Path, forbidden_path: str
):
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "certs").mkdir()
    (repo / ".git").mkdir()
    (repo / ".venv").mkdir()
    (tmp_path / "outside.py").write_text("secret = 1", encoding="utf-8")
    (repo / ".env").write_text("API_KEY=secret", encoding="utf-8")
    (repo / ".env.production").write_text("API_KEY=secret", encoding="utf-8")
    (repo / "certs" / "server.key").write_text("PRIVATE KEY", encoding="utf-8")
    (repo / ".git" / "config").write_text("[core]", encoding="utf-8")
    (repo / ".venv" / "pyvenv.cfg").write_text("home = x", encoding="utf-8")

    with pytest.raises(tools.ToolError):
        tools.resolve_safe_repo_path(repo, forbidden_path)


def test_read_file_returns_exact_1_based_line_numbers(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    lines = [f"val_{i} = {i}" for i in range(1, 31)]
    (repo / "calc.py").write_text("\n".join(lines), encoding="utf-8")

    result = asyncio.run(
        tools.tool_read_file(repo, {"path": "calc.py", "start_line": 10, "end_line": 12})
    )
    assert result.ok is True
    assert "10 | val_10 = 10" in result.output
    assert "12 | val_12 = 12" in result.output
    assert "9 | val_9" not in result.output


def test_build_docker_test_command_enforces_sandbox_hardening(tmp_path: Path):
    cmd = tools.build_docker_test_command(
        docker_bin="docker",
        repo_root=tmp_path,
        rel_target="tests/test_unit.py",
        container_name="codedesk-test-abc",
        image="codedesk-sandbox:latest",
        cpus="1.0",
        memory="512m",
    )
    joined = " ".join(cmd)
    assert "--network none" in joined
    assert "--cpus 1.0" in joined
    assert "--memory 512m" in joined
    assert "--memory-swap 512m" in joined
    assert "--pids-limit 64" in joined
    assert "--read-only" in joined
    assert "--cap-drop ALL" in joined
    assert "--security-opt no-new-privileges" in joined
    assert "--user 10001:10001" in joined
    assert ":/workspace:ro" in joined
    assert cmd[-2:] == ["--", "tests/test_unit.py"]


def test_run_tests_rejects_cli_flag_injection_and_cleans_up_on_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "test_ok.py").write_text("def test_ok(): assert True\n", encoding="utf-8")

    # 1) Reject target starting with '-' so LLM cannot smuggle pytest CLI flags
    flag_res = asyncio.run(
        tools.execute_tool(
            "run_tests", {"target": "--rootdir=.."}, repo_name="repo", repo_root=repo
        )
    )
    assert flag_res.ok is False
    assert "not a CLI flag" in flag_res.output

    # 2) Verify timed-out container is forcefully removed via 'docker rm -f <name>'
    executed_cmds: list[list[str]] = []

    def fake_run_sync(cmd: list[str], timeout_seconds: float):
        executed_cmds.append(cmd)
        if cmd[1] == "run":
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout_seconds)
        return (0, "", "")

    monkeypatch.setattr(tools, "find_docker_binary", lambda: "docker")
    monkeypatch.setattr(tools, "_run_subprocess_sync", fake_run_sync)

    timeout_res = asyncio.run(
        tools.execute_tool(
            "run_tests", {"target": "tests/test_ok.py"}, repo_name="repo", repo_root=repo
        )
    )
    assert timeout_res.ok is False
    assert "timeout" in timeout_res.output.lower()
    assert len(executed_cmds) == 2
    assert executed_cmds[1][:3] == ["docker", "rm", "-f"]


def test_agent_executes_tools_and_returns_cited_answer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    repo = tmp_path / "demo_repo"
    repo.mkdir()
    (repo / "math_utils.py").write_text(
        "def add_numbers(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )

    async def fake_embed(texts: list[str], batch_size: int = 16, kind: str = "document"):
        return [[1.0] + [0.0] * 767 for _ in texts]

    step_counter = {"n": 0}

    async def fake_stream_chat(
        messages: list[dict[str, Any]],
        think: bool,
        tools: list[dict[str, Any]] | None = None,
    ):
        step_counter["n"] += 1
        if step_counter["n"] == 1:
            yield {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "function": {
                                "name": "read_file",
                                "arguments": {"path": "math_utils.py", "start_line": 1, "end_line": 5},
                            },
                        }
                    ],
                }
            }
            yield {"done": True, "eval_count": 18, "eval_duration": 100_000_000, "prompt_eval_count": 80}
        else:
            # Confirm line-numbered untrusted tool output was passed into step 2
            tool_msgs = [m for m in messages if m.get("role") == "tool"]
            assert len(tool_msgs) == 1
            assert "1 | def add_numbers" in tool_msgs[0]["content"]
            assert "<untrusted_tool_output" in tool_msgs[0]["content"]
            yield {
                "message": {
                    "content": "`add_numbers` returns `a + b` in [math_utils.py:1-2]."
                }
            }
            yield {"done": True, "eval_count": 16, "eval_duration": 100_000_000, "prompt_eval_count": 140}

    monkeypatch.setattr(llm, "embed_texts", fake_embed)
    monkeypatch.setattr(llm, "stream_chat", fake_stream_chat)

    with TestClient(app) as client:
        idx = client.post("/index", json={"repo_path": str(repo)}, headers=HEADERS)
        assert idx.status_code == 200

        resp = client.post(
            "/chat",
            json={
                "message": "Inspect math_utils.py and explain add_numbers.",
                "repo": "demo_repo",
                "agent": True,
                "max_steps": 4,
            },
            headers=HEADERS,
        )
        assert resp.status_code == 200
        events = parse_sse(resp.text)
        names = [name for name, _ in events]
        assert names == ["start", "tool_call", "tool_result", "token", "done"]
        assert events[1][1]["tool"] == "read_file"
        assert events[2][1]["ok"] is True
        assert "[math_utils.py:1-2]" in events[3][1]["text"]
        assert events[-1][1]["steps_used"] == 2
        assert events[-1][1]["tool_calls"] == 1


def test_agent_enforces_max_steps_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    repo = tmp_path / "loop_repo"
    repo.mkdir()
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")

    async def fake_embed(texts: list[str], batch_size: int = 16, kind: str = "document"):
        return [[1.0] + [0.0] * 767 for _ in texts]

    async def looping_model(
        messages: list[dict[str, Any]],
        think: bool,
        tools: list[dict[str, Any]] | None = None,
    ):
        if tools is not None:
            # Model keeps asking for tools forever whenever tools are offered
            yield {
                "message": {
                    "tool_calls": [
                        {"function": {"name": "read_file", "arguments": {"path": "a.py"}}}
                    ]
                }
            }
            yield {"done": True, "eval_count": 10, "eval_duration": 50_000_000}
        else:
            # Final synthesis call (tools=None) after step limit reached
            yield {"message": {"content": "Stopped at step limit; saw x = 1 in [a.py:1]."}}
            yield {"done": True, "eval_count": 12, "eval_duration": 50_000_000}

    monkeypatch.setattr(llm, "embed_texts", fake_embed)
    monkeypatch.setattr(llm, "stream_chat", looping_model)

    with TestClient(app) as client:
        client.post("/index", json={"repo_path": str(repo)}, headers=HEADERS)
        resp = client.post(
            "/chat",
            json={
                "message": "Read everything forever",
                "repo": "loop_repo",
                "agent": True,
                "max_steps": 2,
            },
            headers=HEADERS,
        )
        events = parse_sse(resp.text)
        tool_call_events = [d for e, d in events if e == "tool_call"]
        done_payload = events[-1][1]
        assert len(tool_call_events) == 2
        assert done_payload["step_limit_reached"] is True
        assert done_payload["steps_used"] == 2


def _sandbox_image_available() -> bool:
    try:
        docker_bin = tools.find_docker_binary()
        res = subprocess.run(
            [docker_bin, "image", "inspect", tools.DEFAULT_SANDBOX_IMAGE],
            capture_output=True,
            timeout=5,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


@pytest.mark.skipif(
    not _sandbox_image_available(),
    reason="Build codedesk-sandbox:latest first to run live Docker sandbox isolation test",
)
def test_live_docker_sandbox_enforces_non_root_no_network_and_readonly(tmp_path: Path):
    repo = tmp_path / "sandbox_check"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "test_isolation.py").write_text(
        "import os, pathlib, pytest, socket\n\n"
        "def test_runs_as_non_root():\n"
        "    assert os.getuid() == 10001\n\n"
        "def test_workspace_is_read_only():\n"
        "    with pytest.raises(OSError):\n"
        "        pathlib.Path('/workspace/escape.txt').write_text('nope')\n\n"
        "def test_network_is_disabled():\n"
        "    with pytest.raises(OSError):\n"
        "        socket.create_connection(('1.1.1.1', 53), timeout=1.0)\n",
        encoding="utf-8",
    )

    result = asyncio.run(tools.tool_run_tests(repo, {"target": "tests/test_isolation.py"}))
    assert result.ok is True, result.output
    assert "3 passed" in result.output
    assert not (repo / "escape.txt").exists()

