import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest

from app import db, llm
from app.main import app

HEADERS = {"X-API-Key": "test-secret-key"}
CONV_A = "11111111-1111-1111-1111-111111111111"
CONV_B = "22222222-2222-2222-2222-222222222222"


def parse_sse(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse an SSE response body into [(event_name, json_payload), ...]."""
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
    db_file = (tmp_path / "test.db").as_posix()
    monkeypatch.setenv("API_KEY", "test-secret-key")
    monkeypatch.setenv("MODEL", "fake-qwen")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file}")
    monkeypatch.setenv("ALLOW_SQLITE_FOR_TESTS", "1")
    monkeypatch.setenv("NUM_CTX", "4096")


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    async def fake_stream_chat(messages: list[dict[str, Any]], think: bool):
        calls.append({"messages": list(messages), "think": think})
        if think:
            yield {"message": {"thinking": "Let me reason step by step."}}
        yield {"message": {"content": "hello"}}
        yield {"message": {"content": " world"}}
        yield {
            "done": True,
            "eval_count": 10,
            "eval_duration": 500_000_000,
            "prompt_eval_count": 24,
        }

    monkeypatch.setattr(llm, "stream_chat", fake_stream_chat)
    return calls


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


def test_rejects_missing_and_wrong_api_key(seen):
    with TestClient(app) as client:
        missing = client.post("/chat", json={"message": "hi"})
        assert missing.status_code == 401
        assert missing.json()["detail"] == "Missing X-API-Key header"

        wrong = client.post(
            "/chat",
            json={"message": "hi"},
            headers={"X-API-Key": "wrong-key"},
        )
        assert wrong.status_code == 401
        assert wrong.json()["detail"] == "Invalid API key"
    assert seen == []


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"message": ""},
        {"message": "   \n\t  "},
        {"message": "x" * 8001},
        {"message": "hi", "mode": "turbo"},
        {"message": "hi", "conversation_id": "not-a-uuid"},
        {"message": "hi", "unexpected_field": True},
    ],
)
def test_validates_request_input(seen, bad_payload):
    with TestClient(app) as client:
        response = client.post("/chat", json=bad_payload, headers=HEADERS)
        assert response.status_code == 422
    assert seen == []


def test_fast_mode_streams_and_remembers_history(seen):
    with TestClient(app) as client:
        for text in ("first", "    def indented():\n        pass"):
            reply = client.post(
                "/chat",
                json={"message": text, "conversation_id": CONV_A},
                headers=HEADERS,
            )
            assert reply.status_code == 200
            events = parse_sse(reply.text)
            names = [name for name, _ in events]
            assert names == ["start", "token", "token", "done"]
            done_payload = dict(events[-1][1])
            assert done_payload["tokens_per_second"] == 20.0
            assert done_payload["eval_count"] == 10
            assert done_payload["prompt_eval_count"] == 24

    assert seen[0]["think"] is False
    assert [m["content"] for m in seen[1]["messages"]] == [
        "first",
        "hello world",
        "    def indented():\n        pass",
    ]


def test_deep_mode_streams_thinking_and_isolates_conversations(seen):
    with TestClient(app) as client:
        client.post(
            "/chat",
            json={"message": "secret in A", "conversation_id": CONV_A},
            headers=HEADERS,
        )
        reply_b = client.post(
            "/chat",
            json={"message": "question in B", "mode": "deep", "conversation_id": CONV_B},
            headers=HEADERS,
        )
        assert reply_b.status_code == 200
        events = parse_sse(reply_b.text)
        assert [name for name, _ in events] == ["start", "thinking", "token", "token", "done"]
        assert events[1][1] == {"text": "Let me reason step by step."}

    assert seen[1]["think"] is True
    assert seen[1]["messages"] == [{"role": "user", "content": "question in B"}]


def test_history_is_bounded_to_recent_messages(seen):
    with TestClient(app) as client:
        for i in range(8):
            reply = client.post(
                "/chat",
                json={"message": f"q{i}", "conversation_id": CONV_A},
                headers=HEADERS,
            )
            assert reply.status_code == 200

    # 7 previous turns = 14 messages, bounded to 12 + current user message = 13
    last_call_messages = seen[-1]["messages"]
    assert len(last_call_messages) == 13
    assert last_call_messages[0] == {"role": "user", "content": "q1"}
    assert last_call_messages[-1] == {"role": "user", "content": "q7"}


def test_llm_error_streams_actionable_error_without_polluting_history(monkeypatch, seen):
    original_fake = llm.stream_chat

    async def failing_stream(messages, think):
        raise llm.LLMError("Cannot connect to Ollama at http://127.0.0.1:11434.")
        yield  # pragma: no cover

    with TestClient(app) as client:
        monkeypatch.setattr(llm, "stream_chat", failing_stream)
        failed = client.post(
            "/chat",
            json={"message": "broken turn", "conversation_id": CONV_A},
            headers=HEADERS,
        )
        assert failed.status_code == 200
        events = parse_sse(failed.text)
        assert [name for name, _ in events] == ["start", "error"]
        assert "Cannot connect to Ollama" in events[1][1]["detail"]

        # Restore working stream_chat and verify failed turn was not saved to DB
        monkeypatch.setattr(llm, "stream_chat", original_fake)
        ok = client.post(
            "/chat",
            json={"message": "clean turn", "conversation_id": CONV_A},
            headers=HEADERS,
        )
        assert ok.status_code == 200

    assert seen[-1]["messages"] == [{"role": "user", "content": "clean turn"}]


def test_llm_client_translates_ollama_http_errors(monkeypatch):
    import asyncio
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        if body["model"] == "missing-model":
            return httpx.Response(404, json={"error": "model 'missing-model' not found"})
        if body.get("think") is True:
            return httpx.Response(400, json={"error": "model does not support thinking"})
        return httpx.Response(500, text="boom")

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(llm, "_client", httpx.AsyncClient(transport=transport))

    async def collect(model_name: str, think: bool):
        monkeypatch.setenv("MODEL", model_name)
        return [c async for c in llm.stream_chat([{"role": "user", "content": "hi"}], think=think)]

    with pytest.raises(llm.LLMError, match="was not found in Ollama"):
        asyncio.run(collect("missing-model", False))

    with pytest.raises(llm.LLMError, match="rejected thinking=True"):
        asyncio.run(collect("basic-model", True))


def test_early_stream_end_reports_error(monkeypatch):
    async def truncated_stream(messages, think):
        yield {"message": {"content": "partial"}}

    monkeypatch.setattr(llm, "stream_chat", truncated_stream)
    with TestClient(app) as client:
        reply = client.post("/chat", json={"message": "hi"}, headers=HEADERS)
        events = parse_sse(reply.text)
        assert events[-1][0] == "error"
        assert "ended unexpectedly" in events[-1][1]["detail"]


def test_lifespan_requires_api_key_and_model(monkeypatch):
    monkeypatch.setenv("API_KEY", "   ")
    with pytest.raises(RuntimeError, match="API_KEY"):
        with TestClient(app):
            pass


def test_parse_num_ctx_modes(monkeypatch):
    monkeypatch.delenv("NUM_CTX", raising=False)
    assert llm.parse_num_ctx() == 8192

    monkeypatch.setenv("NUM_CTX", "0")
    assert llm.parse_num_ctx() is None

    monkeypatch.setenv("NUM_CTX", "16384")
    assert llm.parse_num_ctx() == 16384

    monkeypatch.setenv("NUM_CTX", "invalid")
    with pytest.raises(RuntimeError, match="NUM_CTX"):
        llm.parse_num_ctx()
