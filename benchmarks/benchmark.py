"""Stage 5 LLM & Hardware Benchmark Suite for CodeDesk.

Records:
  - Time to first token (TTFT)
  - Tokens per second (per-request decode tok/s and aggregate system tok/s)
  - System RAM & Ollama process RAM (MB)
  - GPU VRAM & Ollama runner VRAM (MB)
  - Exact CPU / GPU memory split (%) and active runner context length from /api/ps

Experiments (--suite):
  - quant       : Compare 4-bit vs 8-bit models + score 20 fixed questions
  - context     : Compare OLLAMA_CONTEXT_LENGTH values (never overridden by request num_ctx)
  - kv          : Compare OLLAMA_KV_CACHE_TYPE f16 vs q8_0 (with OLLAMA_FLASH_ATTENTION=1)
  - concurrency : Compare 1, 4, and 8 concurrent requests across OLLAMA_NUM_PARALLEL values
  - all         : Run all configured suites and write JSON + Markdown reports
"""

import argparse
import asyncio
from dataclasses import asdict, dataclass
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time
from typing import Any

import httpx
import psutil

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_CODEDESK_URL = "http://127.0.0.1:8000"


def normalize_ollama_url(url: str) -> str:
    """When running on the host (outside a container), map host.docker.internal to 127.0.0.1."""
    cleaned = url.strip().rstrip("/")
    if "host.docker.internal" in cleaned and not Path("/.dockerenv").exists():
        return cleaned.replace("host.docker.internal", "127.0.0.1")
    return cleaned

QUESTIONS_PATH = Path(__file__).with_name("questions.json")
RESULTS_JSON_PATH = Path(__file__).with_name("results.json")
REPORT_MD_PATH = Path(__file__).with_name("latest_report.md")

BENCHMARK_PROMPT = (
    "Explain in 4 concise bullet points how a hash table resolves collisions with "
    "separate chaining and when worst-case lookup degrades to O(n)."
)


@dataclass(frozen=True)
class TelemetrySnapshot:
    sys_ram_used_mb: float
    ollama_proc_ram_mb: float
    gpu_vram_used_mb: float | None
    gpu_vram_total_mb: float | None
    ollama_runner_total_mb: float | None
    ollama_vram_mb: float | None
    cpu_pct: float | None
    gpu_pct: float | None
    cpu_gpu_split: str
    active_context_length: int | None
    quantization: str


@dataclass(frozen=True)
class SingleRequestMetrics:
    ttft_s: float
    wall_s: float
    eval_count: int
    prompt_eval_count: int
    model_tps: float
    text: str


def build_ollama_chat_payload(
    model: str,
    prompt: str,
    *,
    request_num_ctx: int | None = None,
    max_tokens: int = 160,
    stream: bool = True,
) -> dict[str, Any]:
    """Build an Ollama /api/chat payload.

    IMPORTANT: request_num_ctx defaults to None so options.num_ctx is OMITTED, ensuring
    request options never override OLLAMA_CONTEXT_LENGTH during context benchmarks.
    """
    options: dict[str, Any] = {
        "temperature": 0.0,
        "num_predict": max_tokens,
    }
    if request_num_ctx is not None:
        options["num_ctx"] = request_num_ctx

    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": stream,
        "think": False,
        "options": options,
    }


def build_codedesk_chat_payload(
    prompt: str,
    *,
    use_server_ctx: bool = True,
) -> dict[str, Any]:
    """Build a CodeDesk POST /chat payload that preserves OLLAMA_CONTEXT_LENGTH."""
    return {
        "message": prompt,
        "mode": "fast",
        "use_server_ctx": use_server_ctx,
    }


def query_nvidia_smi() -> tuple[float | None, float | None]:
    """Return (vram_used_mb, vram_total_mb) from nvidia-smi, or (None, None) if unavailable."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None, None
    try:
        res = subprocess.run(
            [
                exe,
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return None, None
        first_line = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        return float(parts[0]), float(parts[1])
    except Exception:
        return None, None


def query_ollama_process_ram_mb() -> float:
    """Sum RSS memory (MB) across all running Ollama processes."""
    total_bytes = 0
    for proc in psutil.process_iter(["name", "memory_info"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if "ollama" in name and proc.info.get("memory_info") is not None:
                total_bytes += proc.info["memory_info"].rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return round(total_bytes / (1024 * 1024), 1)


def parse_ollama_ps_entry(ps_json: dict[str, Any], model: str) -> dict[str, Any] | None:
    models = ps_json.get("models") or []
    if not models:
        return None
    target = model.strip().lower()
    for item in models:
        names = {
            str(item.get("name") or "").lower(),
            str(item.get("model") or "").lower(),
        }
        if target in names or any(n.startswith(target) for n in names):
            return item
    return models[0]


def compute_cpu_gpu_split(size_bytes: int, size_vram_bytes: int) -> tuple[float, float, str]:
    if size_bytes <= 0:
        return 0.0, 0.0, "unknown"
    gpu_pct = round(100.0 * max(0, min(size_vram_bytes, size_bytes)) / size_bytes, 1)
    cpu_pct = round(100.0 - gpu_pct, 1)
    return cpu_pct, gpu_pct, f"{cpu_pct:.1f}% CPU / {gpu_pct:.1f}% GPU"


async def collect_telemetry(ollama_url: str, model: str) -> TelemetrySnapshot:
    sys_ram_mb = round(psutil.virtual_memory().used / (1024 * 1024), 1)
    ollama_ram_mb = query_ollama_process_ram_mb()
    gpu_used_mb, gpu_total_mb = query_nvidia_smi()

    runner_total_mb: float | None = None
    ollama_vram_mb: float | None = None
    cpu_pct: float | None = None
    gpu_pct: float | None = None
    split_label = "unloaded"
    active_ctx: int | None = None
    quant = ""

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{ollama_url.rstrip('/')}/api/ps")
            if resp.status_code == 200:
                entry = parse_ollama_ps_entry(resp.json(), model)
                if entry is not None:
                    size_b = int(entry.get("size") or 0)
                    vram_b = int(entry.get("size_vram") or 0)
                    runner_total_mb = round(size_b / (1024 * 1024), 1)
                    ollama_vram_mb = round(vram_b / (1024 * 1024), 1)
                    cpu_pct, gpu_pct, split_label = compute_cpu_gpu_split(size_b, vram_b)
                    if entry.get("context_length") is not None:
                        active_ctx = int(entry["context_length"])
                    quant = str(entry.get("details", {}).get("quantization_level") or "")
    except httpx.HTTPError:
        pass

    return TelemetrySnapshot(
        sys_ram_used_mb=sys_ram_mb,
        ollama_proc_ram_mb=ollama_ram_mb,
        gpu_vram_used_mb=gpu_used_mb,
        gpu_vram_total_mb=gpu_total_mb,
        ollama_runner_total_mb=runner_total_mb,
        ollama_vram_mb=ollama_vram_mb,
        cpu_pct=cpu_pct,
        gpu_pct=gpu_pct,
        cpu_gpu_split=split_label,
        active_context_length=active_ctx,
        quantization=quant,
    )


async def measure_single_ollama_request(
    client: httpx.AsyncClient,
    ollama_url: str,
    model: str,
    prompt: str,
    *,
    request_num_ctx: int | None = None,
    max_tokens: int = 160,
) -> SingleRequestMetrics:
    payload = build_ollama_chat_payload(
        model,
        prompt,
        request_num_ctx=request_num_ctx,
        max_tokens=max_tokens,
        stream=True,
    )
    started = time.perf_counter()
    first_token: float | None = None
    pieces: list[str] = []
    final: dict[str, Any] = {}

    async with client.stream(
        "POST", f"{ollama_url.rstrip('/')}/api/chat", json=payload
    ) as resp:
        if resp.status_code != 200:
            body = (await resp.aread()).decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama returned HTTP {resp.status_code}: {body}")
        async for line in resp.aiter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            if "error" in chunk:
                raise RuntimeError(f"Ollama stream error: {chunk['error']}")
            msg = chunk.get("message", {})
            piece = msg.get("content") or ""
            think_piece = msg.get("thinking") or ""
            if first_token is None and (piece or think_piece):
                first_token = time.perf_counter() - started
            if piece:
                pieces.append(piece)
            if chunk.get("done"):
                final = chunk

    wall_s = time.perf_counter() - started
    eval_count = int(final.get("eval_count") or 0)
    prompt_eval = int(final.get("prompt_eval_count") or 0)
    eval_s = (final.get("eval_duration") or 0) / 1e9
    tps = round(eval_count / eval_s, 1) if eval_s > 0 else round(eval_count / max(wall_s, 1e-6), 1)

    return SingleRequestMetrics(
        ttft_s=round(first_token if first_token is not None else wall_s, 3),
        wall_s=round(wall_s, 3),
        eval_count=eval_count,
        prompt_eval_count=prompt_eval,
        model_tps=tps,
        text="".join(pieces),
    )


async def measure_single_codedesk_request(
    client: httpx.AsyncClient,
    codedesk_url: str,
    api_key: str,
    prompt: str,
) -> SingleRequestMetrics:
    payload = build_codedesk_chat_payload(prompt, use_server_ctx=True)
    headers = {"X-API-Key": api_key}
    started = time.perf_counter()
    first_token: float | None = None
    pieces: list[str] = []
    done_data: dict[str, Any] = {}

    async with client.stream(
        "POST", f"{codedesk_url.rstrip('/')}/chat", json=payload, headers=headers
    ) as resp:
        if resp.status_code != 200:
            body = (await resp.aread()).decode("utf-8", errors="replace")
            raise RuntimeError(f"CodeDesk /chat returned HTTP {resp.status_code}: {body}")
        event = ""
        async for line in resp.aiter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
                if event in ("token", "thinking") and first_token is None:
                    first_token = time.perf_counter() - started
                if event == "token":
                    pieces.append(data.get("text", ""))
                elif event == "error":
                    raise RuntimeError(f"CodeDesk SSE error: {data.get('detail')}")
                elif event == "done":
                    done_data = data

    wall_s = time.perf_counter() - started
    return SingleRequestMetrics(
        ttft_s=round(first_token if first_token is not None else wall_s, 3),
        wall_s=round(wall_s, 3),
        eval_count=int(done_data.get("eval_count") or 0),
        prompt_eval_count=int(done_data.get("prompt_eval_count") or 0),
        model_tps=float(done_data.get("tokens_per_second") or 0.0),
        text="".join(pieces),
    )


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or len(data) != 20:
        raise ValueError(f"Expected 20 fixed questions in {path}, found {len(data)}")
    return data


def score_answer(answer: str, expected_any: list[str]) -> bool:
    """Case-insensitive deterministic grader for the 20 fixed benchmark questions."""
    normalized = " ".join(answer.strip().lower().split())
    if not normalized:
        return False
    return any(exp.lower() in normalized for exp in expected_any)


async def evaluate_20_questions(
    ollama_url: str,
    model: str,
    questions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    items = questions if questions is not None else load_questions()
    correct = 0
    details: list[dict[str, Any]] = []

    timeout = httpx.Timeout(300.0, connect=10.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        for q in items:
            metrics = await measure_single_ollama_request(
                client,
                ollama_url,
                model,
                q["prompt"],
                request_num_ctx=None,
                max_tokens=80,
            )
            passed = score_answer(metrics.text, q["expected_any"])
            if passed:
                correct += 1
            details.append(
                {
                    "id": q["id"],
                    "category": q["category"],
                    "passed": passed,
                    "answer": metrics.text.strip()[:160],
                    "ttft_s": metrics.ttft_s,
                    "tps": metrics.model_tps,
                }
            )

    return {
        "correct": correct,
        "total": len(items),
        "accuracy_pct": round(100.0 * correct / len(items), 1),
        "details": details,
    }


class OllamaServerManager:
    """Restarts 'ollama serve' cleanly on Windows so server-level env vars take effect."""

    def __init__(self, ollama_url: str = DEFAULT_OLLAMA_URL) -> None:
        self.ollama_url = ollama_url.rstrip("/")
        self._proc: subprocess.Popen[Any] | None = None

    def _find_ollama_exe(self) -> str:
        found = shutil.which("ollama")
        if found:
            return found
        candidate = (
            Path(os.getenv("LOCALAPPDATA", "")) / "Programs/Ollama/ollama.exe"
        )
        if candidate.is_file():
            return str(candidate)
        raise RuntimeError("Could not locate 'ollama' executable.")

    def stop_all_ollama(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None

        # Also stop any desktop tray 'ollama app.exe' / 'ollama.exe' holding :11434
        for proc in psutil.process_iter(["name"]):
            try:
                name = (proc.info.get("name") or "").lower()
                if name in ("ollama.exe", "ollama app.exe", "ollama"):
                    proc.terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        deadline = time.time() + 10.0
        while time.time() < deadline:
            alive = [
                p
                for p in psutil.process_iter(["name"])
                if (p.info.get("name") or "").lower()
                in ("ollama.exe", "ollama app.exe", "ollama")
            ]
            if not alive:
                break
            time.sleep(0.3)

    async def start_with_env(self, env_overrides: dict[str, str], detach: bool = False) -> None:
        self.stop_all_ollama()
        exe = self._find_ollama_exe()
        env = os.environ.copy()
        for key in (
            "OLLAMA_CONTEXT_LENGTH",
            "OLLAMA_KV_CACHE_TYPE",
            "OLLAMA_FLASH_ATTENTION",
            "OLLAMA_NUM_PARALLEL",
        ):
            env.pop(key, None)
        env.update(env_overrides)

        creationflags = 0
        if os.name == "nt":
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP
            if detach:
                creationflags |= subprocess.DETACHED_PROCESS | getattr(
                    subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0
                )

        try:
            proc = subprocess.Popen(
                [exe, "serve"],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
            )
        except OSError:
            # Fallback if parent job object does not permit breakaway
            fallback_flags = (
                subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
                if os.name == "nt" and detach
                else (subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
            )
            proc = subprocess.Popen(
                [exe, "serve"],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=fallback_flags,
            )
        if not detach:
            self._proc = proc

        async with httpx.AsyncClient(timeout=3.0) as client:
            for _ in range(40):
                try:
                    r = await client.get(f"{self.ollama_url}/api/tags")
                    if r.status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.4)
        raise RuntimeError("Timed out waiting for 'ollama serve' to become ready.")


async def run_workload_cell(
    *,
    label: str,
    ollama_url: str,
    model: str,
    concurrency: int = 1,
    expected_ctx: int | None = None,
    target: str = "ollama",
    codedesk_url: str = DEFAULT_CODEDESK_URL,
    api_key: str = "",
    max_tokens: int = 160,
    env_used: dict[str, str] | None = None,
) -> dict[str, Any]:
    timeout = httpx.Timeout(300.0, connect=10.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        # 1) Warmup request so model weights & KV cache are allocated before steady-state measurement
        warm_t0 = time.perf_counter()
        if target == "codedesk":
            await measure_single_codedesk_request(
                client, codedesk_url, api_key, "Reply with one word: ready"
            )
        else:
            await measure_single_ollama_request(
                client,
                ollama_url,
                model,
                "Reply with one word: ready",
                request_num_ctx=None,
                max_tokens=16,
            )
        warmup_s = round(time.perf_counter() - warm_t0, 2)

        # 2) Run 1, 4, or 8 concurrent measured requests
        batch_t0 = time.perf_counter()
        if target == "codedesk":
            tasks = [
                measure_single_codedesk_request(
                    client, codedesk_url, api_key, f"[{i}] {BENCHMARK_PROMPT}"
                )
                for i in range(concurrency)
            ]
        else:
            tasks = [
                measure_single_ollama_request(
                    client,
                    ollama_url,
                    model,
                    f"[{i}] {BENCHMARK_PROMPT}",
                    request_num_ctx=None,  # NEVER override OLLAMA_CONTEXT_LENGTH
                    max_tokens=max_tokens,
                )
                for i in range(concurrency)
            ]
        results = await asyncio.gather(*tasks)
        batch_wall_s = max(time.perf_counter() - batch_t0, 1e-6)

    telemetry = await collect_telemetry(ollama_url, model)
    ttfts = [r.ttft_s for r in results]
    tps_list = [r.model_tps for r in results]
    total_tokens = sum(r.eval_count for r in results)
    aggregate_tps = round(total_tokens / batch_wall_s, 1)

    ctx_verified = (
        telemetry.active_context_length == expected_ctx
        if (expected_ctx is not None and telemetry.active_context_length is not None)
        else None
    )

    row = {
        "label": label,
        "model": model,
        "quantization": telemetry.quantization,
        "concurrency": concurrency,
        "env": env_used or {},
        "warmup_s": warmup_s,
        "ttft_mean_s": round(statistics.mean(ttfts), 3),
        "ttft_p50_s": round(statistics.median(ttfts), 3),
        "ttft_max_s": round(max(ttfts), 3),
        "per_req_tps": round(statistics.mean(tps_list), 1),
        "aggregate_tps": aggregate_tps,
        "total_out_tokens": total_tokens,
        "active_context_length": telemetry.active_context_length,
        "context_verified": ctx_verified,
        "telemetry": asdict(telemetry),
    }
    print(
        f"  [{label}] model={model} ({telemetry.quantization}) | ctx={telemetry.active_context_length} | "
        f"c={concurrency} | TTFT(p50)={row['ttft_p50_s']}s | tok/s={row['per_req_tps']} "
        f"(agg={aggregate_tps}) | VRAM={telemetry.gpu_vram_used_mb}MB "
        f"(ollama={telemetry.ollama_vram_mb}MB) | RAM={telemetry.sys_ram_used_mb}MB | "
        f"split={telemetry.cpu_gpu_split}"
    )
    return row


def render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# CodeDesk Stage 5 Benchmark Report",
        "",
        f"- **Generated (UTC):** `{report['generated_at']}`",
        f"- **Host Total RAM:** `{report['host']['ram_total_gb']} GB`",
        f"- **Logical CPUs:** `{report['host']['logical_cpus']}`",
        "",
        "## Throughput, Latency & Memory Table",
        "",
        "| Experiment | Model (Quant) | Active Ctx | Conc. | TTFT p50 (s) | TTFT max (s) | Decode tok/s | Aggregate tok/s | GPU VRAM (MB) | Ollama VRAM (MB) | Sys RAM (MB) | CPU / GPU Split | 20-Q Score |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :---: |",
    ]
    for row in report["runs"]:
        tel = row["telemetry"]
        q_score = (
            f"{row['quality']['correct']}/{row['quality']['total']} ({row['quality']['accuracy_pct']}%)"
            if "quality" in row
            else "-"
        )
        lines.append(
            f"| {row['label']} | `{row['model']}` ({row['quantization'] or '-'}) | "
            f"{row['active_context_length'] or '-'} | {row['concurrency']} | "
            f"{row['ttft_p50_s']:.3f} | {row['ttft_max_s']:.3f} | "
            f"{row['per_req_tps']:.1f} | {row['aggregate_tps']:.1f} | "
            f"{tel['gpu_vram_used_mb'] or '-'} | {tel['ollama_vram_mb'] or '-'} | "
            f"{tel['sys_ram_used_mb']:.0f} | {tel['cpu_gpu_split']} | {q_score} |"
        )
    lines.append("")
    return "\n".join(lines)


async def async_main(args: argparse.Namespace) -> int:
    manager = OllamaServerManager(args.ollama_url) if args.manage_ollama else None
    runs: list[dict[str, Any]] = []

    async def apply_env(env_vars: dict[str, str]) -> None:
        if manager is not None:
            print(f"\n-> Restarting 'ollama serve' with {env_vars}...")
            await manager.start_with_env(env_vars)
        else:
            print(f"\n-> Using running Ollama server (expected env: {env_vars})")

    try:
        if args.suite in ("quant", "all"):
            print("\n=== Suite 1: 4-bit vs 8-bit Quantisation + 20 Fixed Questions ===")
            quant_env = {"OLLAMA_CONTEXT_LENGTH": "8192", "OLLAMA_NUM_PARALLEL": "1"}
            await apply_env(quant_env)
            for tag_label, model_name in (
                ("quant_4bit", args.model_q4),
                ("quant_8bit", args.model_q8),
            ):
                if not model_name or model_name.strip().lower() in ("none", "-"):
                    continue
                row = await run_workload_cell(
                    label=tag_label,
                    ollama_url=args.ollama_url,
                    model=model_name,
                    concurrency=1,
                    expected_ctx=8192,
                    target=args.target,
                    codedesk_url=args.codedesk_url,
                    api_key=args.api_key,
                    max_tokens=args.max_tokens,
                    env_used=quant_env,
                )
                if not args.skip_questions:
                    print(f"  Scoring 20 fixed questions on {model_name}...")
                    row["quality"] = await evaluate_20_questions(args.ollama_url, model_name)
                    print(
                        f"  -> Score: {row['quality']['correct']}/20 "
                        f"({row['quality']['accuracy_pct']}%)"
                    )
                runs.append(row)

        if args.suite in ("context", "all"):
            print("\n=== Suite 2: Context Length Scaling (OLLAMA_CONTEXT_LENGTH) ===")
            ctx_values = [int(x.strip()) for x in args.contexts.split(",") if x.strip()]
            for ctx in ctx_values:
                env_vars = {
                    "OLLAMA_CONTEXT_LENGTH": str(ctx),
                    "OLLAMA_NUM_PARALLEL": "1",
                }
                await apply_env(env_vars)
                row = await run_workload_cell(
                    label=f"ctx_{ctx}",
                    ollama_url=args.ollama_url,
                    model=args.model,
                    concurrency=1,
                    expected_ctx=ctx,
                    target=args.target,
                    codedesk_url=args.codedesk_url,
                    api_key=args.api_key,
                    max_tokens=args.max_tokens,
                    env_used=env_vars,
                )
                runs.append(row)

        if args.suite in ("kv", "all"):
            print("\n=== Suite 3: KV Cache Quantisation (f16 vs q8_0, Flash Attention=1) ===")
            for kv_type in ("f16", "q8_0"):
                env_vars = {
                    "OLLAMA_CONTEXT_LENGTH": str(args.kv_context),
                    "OLLAMA_FLASH_ATTENTION": "1",
                    "OLLAMA_KV_CACHE_TYPE": kv_type,
                    "OLLAMA_NUM_PARALLEL": "1",
                }
                await apply_env(env_vars)
                row = await run_workload_cell(
                    label=f"kv_{kv_type}_ctx{args.kv_context}",
                    ollama_url=args.ollama_url,
                    model=args.model,
                    concurrency=1,
                    expected_ctx=args.kv_context,
                    target=args.target,
                    codedesk_url=args.codedesk_url,
                    api_key=args.api_key,
                    max_tokens=args.max_tokens,
                    env_used=env_vars,
                )
                runs.append(row)

        if args.suite in ("concurrency", "all"):
            print("\n=== Suite 4: Concurrency (1, 4, 8 requests) x OLLAMA_NUM_PARALLEL ===")
            parallel_values = [
                int(x.strip()) for x in args.parallel_slots.split(",") if x.strip()
            ]
            conc_values = [
                int(x.strip()) for x in args.concurrencies.split(",") if x.strip()
            ]
            for num_parallel in parallel_values:
                env_vars = {
                    "OLLAMA_CONTEXT_LENGTH": str(args.concurrency_context),
                    "OLLAMA_FLASH_ATTENTION": "1",
                    "OLLAMA_NUM_PARALLEL": str(num_parallel),
                }
                await apply_env(env_vars)
                for conc in conc_values:
                    row = await run_workload_cell(
                        label=f"par{num_parallel}_conc{conc}",
                        ollama_url=args.ollama_url,
                        model=args.model,
                        concurrency=conc,
                        expected_ctx=args.concurrency_context * num_parallel,
                        target=args.target,
                        codedesk_url=args.codedesk_url,
                        api_key=args.api_key,
                        max_tokens=args.max_tokens,
                        env_used=env_vars,
                    )
                    runs.append(row)
    finally:
        if manager is not None:
            print("\n-> Restoring clean default 'ollama serve' background daemon...")
            await manager.start_with_env({}, detach=True)

    report = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "host": {
            "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 1),
            "logical_cpus": psutil.cpu_count(logical=True),
        },
        "runs": runs,
    }
    RESULTS_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = render_markdown_report(report)
    REPORT_MD_PATH.write_text(md, encoding="utf-8")
    print(f"\nSaved JSON results to {RESULTS_JSON_PATH}")
    print(f"Saved Markdown report to {REPORT_MD_PATH}\n")
    print(md)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CodeDesk Stage 5 LLM Benchmark Suite")
    parser.add_argument(
        "--suite",
        choices=("quant", "context", "kv", "concurrency", "all"),
        default="all",
    )
    parser.add_argument("--model", default=os.getenv("MODEL", "qwen3.5:9b"))
    parser.add_argument("--model-q4", default="qwen3.5:4b-q4_K_M")
    parser.add_argument("--model-q8", default="qwen3.5:4b-q8_0")
    parser.add_argument("--contexts", default="2048,8192,16384,32768")
    parser.add_argument("--kv-context", type=int, default=16384)
    parser.add_argument("--parallel-slots", default="1,2,4")
    parser.add_argument("--concurrencies", default="1,4,8")
    parser.add_argument("--concurrency-context", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=120)
    parser.add_argument("--skip-questions", action="store_true")
    parser.add_argument(
        "--manage-ollama",
        action="store_true",
        help="Automatically restart 'ollama serve' with exact server env vars per test cell.",
    )
    parser.add_argument("--target", choices=("ollama", "codedesk"), default="ollama")
    parser.add_argument(
        "--ollama-url",
        default=normalize_ollama_url(os.getenv("OLLAMA_URL", DEFAULT_OLLAMA_URL)),
    )
    parser.add_argument("--codedesk-url", default=os.getenv("CODEDESK_URL", DEFAULT_CODEDESK_URL))
    parser.add_argument("--api-key", default=os.getenv("API_KEY", ""))
    parsed = parser.parse_args(argv)
    parsed.ollama_url = normalize_ollama_url(parsed.ollama_url)
    return parsed


if __name__ == "__main__":
    raise SystemExit(asyncio.run(async_main(parse_args())))
