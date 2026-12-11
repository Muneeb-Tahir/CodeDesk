import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest

from app import llm
from app.main import app
from benchmarks import benchmark

HEADERS = {"X-API-Key": "test-secret-key"}


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    db_file = (tmp_path / "bench_test.db").as_posix()
    monkeypatch.setenv("API_KEY", "test-secret-key")
    monkeypatch.setenv("MODEL", "fake-qwen")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file}")
    monkeypatch.setenv("ALLOW_SQLITE_FOR_TESTS", "1")


def test_benchmark_payload_never_overrides_server_context_length():
    payload = benchmark.build_ollama_chat_payload("qwen3.5:9b", "hello")
    assert "num_ctx" not in payload["options"]

    explicit = benchmark.build_ollama_chat_payload("qwen3.5:9b", "hello", request_num_ctx=4096)
    assert explicit["options"]["num_ctx"] == 4096

    cd_payload = benchmark.build_codedesk_chat_payload("hello")
    assert cd_payload["use_server_ctx"] is True
    assert benchmark.normalize_ollama_url("http://host.docker.internal:11434") == "http://127.0.0.1:11434"


def test_parse_num_ctx_respects_use_server_ctx_and_ollama_context_length(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("NUM_CTX", "8192")
    assert llm.parse_num_ctx(use_server_ctx=True) is None
    assert llm.parse_num_ctx(use_server_ctx=False) == 8192

    monkeypatch.delenv("NUM_CTX", raising=False)
    monkeypatch.setenv("OLLAMA_CONTEXT_LENGTH", "16384")
    assert llm.parse_num_ctx() is None


def test_chat_endpoint_use_server_ctx_omits_num_ctx_option(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("NUM_CTX", "8192")
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content.decode()))
        ndjson = (
            json.dumps({"message": {"content": "ok"}})
            + "\n"
            + json.dumps({"done": True, "eval_count": 2, "eval_duration": 20_000_000})
            + "\n"
        )
        return httpx.Response(200, text=ndjson)

    with TestClient(app) as client:
        monkeypatch.setattr(
            llm, "_client", httpx.AsyncClient(transport=httpx.MockTransport(handler))
        )
        resp = client.post(
            "/chat",
            json={"message": "context test", "use_server_ctx": True},
            headers=HEADERS,
        )
        assert resp.status_code == 200

    assert len(captured_payloads) == 1
    assert "options" not in captured_payloads[0]


def test_twenty_fixed_questions_and_deterministic_scorer():
    questions = benchmark.load_questions()
    assert len(questions) == 20
    ids = {q["id"] for q in questions}
    assert len(ids) == 20

    assert benchmark.score_answer("The output is [1, 2].", ["[1, 2]", "[1,2]"]) is True
    assert benchmark.score_answer("O(log n)", ["o(log n)"]) is True
    assert benchmark.score_answer("--network=none", ["--network none", "--network=none"]) is True
    assert benchmark.score_answer("O(n^2)", ["o(log n)"]) is False
    assert benchmark.score_answer("   ", ["202"]) is False


def test_cpu_gpu_split_and_ps_parser():
    cpu_pct, gpu_pct, label = benchmark.compute_cpu_gpu_split(6_386_069_009, 5_597_917_347)
    assert cpu_pct == 12.3
    assert gpu_pct == 87.7
    assert label == "12.3% CPU / 87.7% GPU"

    assert benchmark.compute_cpu_gpu_split(1000, 1000) == (0.0, 100.0, "0.0% CPU / 100.0% GPU")
    assert benchmark.compute_cpu_gpu_split(1000, 0) == (100.0, 0.0, "100.0% CPU / 0.0% GPU")

    sample_ps = {
        "models": [
            {
                "name": "qwen3.5:9b",
                "size": 6_000_000_000,
                "size_vram": 5_400_000_000,
                "context_length": 16384,
                "details": {"quantization_level": "Q4_K_M"},
            }
        ]
    }
    entry = benchmark.parse_ollama_ps_entry(sample_ps, "qwen3.5:9b")
    assert entry is not None
    assert entry["context_length"] == 16384


def test_measure_single_request_and_markdown_rendering():
    def handler(request: httpx.Request) -> httpx.Response:
        ndjson = (
            json.dumps({"message": {"content": "[1, 2]"}})
            + "\n"
            + json.dumps(
                {
                    "done": True,
                    "eval_count": 20,
                    "prompt_eval_count": 15,
                    "eval_duration": 400_000_000,
                }
            )
            + "\n"
        )
        return httpx.Response(200, text=ndjson)

    async def run_mock():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await benchmark.measure_single_ollama_request(
                client, "http://127.0.0.1:11434", "fake-qwen", "test prompt"
            )

    metrics = asyncio.run(run_mock())
    assert metrics.eval_count == 20
    assert metrics.model_tps == 50.0
    assert metrics.text == "[1, 2]"

    report = {
        "generated_at": "2026-12-09T00:00:00+00:00",
        "host": {"ram_total_gb": 15.7, "logical_cpus": 20},
        "runs": [
            {
                "label": "ctx_8192",
                "model": "qwen3.5:9b",
                "quantization": "Q4_K_M",
                "concurrency": 1,
                "ttft_p50_s": 0.25,
                "ttft_max_s": 0.25,
                "per_req_tps": 48.0,
                "aggregate_tps": 48.0,
                "active_context_length": 8192,
                "telemetry": {
                    "gpu_vram_used_mb": 6384.0,
                    "ollama_vram_mb": 5338.6,
                    "sys_ram_used_mb": 10200.0,
                    "cpu_gpu_split": "12.3% CPU / 87.7% GPU",
                },
                "quality": {"correct": 19, "total": 20, "accuracy_pct": 95.0},
            }
        ],
    }
    md = benchmark.render_markdown_report(report)
    assert "12.3% CPU / 87.7% GPU" in md
    assert "19/20 (95.0%)" in md
