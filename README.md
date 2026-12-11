# CodeDesk

CodeDesk is a local coding assistant backend built with FastAPI, Ollama, PostgreSQL (`pgvector`), Redis, and Docker.

I built this project to explore how a local LLM coding assistant works end to end on consumer hardware (an 8 GB VRAM laptop GPU): streaming chat over SSE, indexing source code for retrieval-augmented generation (RAG), running a tool-calling agent inside a restricted Docker sandbox, offloading repository security scans to a Redis worker, and benchmarking how quantisation, context length, KV-cache precision, and concurrency affect latency and memory.

## What It Does

- **Streaming Chat API (`/chat`):** Async FastAPI endpoint using Server-Sent Events (SSE), `X-API-Key` authentication (`secrets.compare_digest`), bounded conversation history, and `fast` / `deep` modes (streams reasoning tokens separately when supported by the model).
- **Code Search with Citations (`/index`, `/repos`):** Splits repository files into overlapping 50-line chunks with 1-based line numbers, embeds them locally with `nomic-embed-text`, and stores vectors in PostgreSQL using a `pgvector` HNSW cosine index. Combines vector similarity with identifier matching so answers cite exact `[file:start-end]` line ranges while keeping prompts within the context budget.
- **Tool-Calling Agent:** Supports `search_code`, `read_file`, and `run_tests` with a configurable step limit (`max_steps=6`). File access is restricted to the indexed repository directory (blocking `..`, symlinks, and secret files like `.env`). Test suites run inside a disposable Docker container with `--network none`, a read-only bind mount, CPU/memory/PID limits, and a non-root user.
- **Queued Security Scan (`/scan`, `/scan/{job_id}`):** Enqueues scan jobs in Redis (`HTTP 202`) so long scans do not block the API. A background worker (`python -m app.worker`) audits files for common vulnerabilities and validates the JSON output (`file`, `line`, `severity`, `explanation`, `fix`) with Pydantic, retrying automatically if the model returns invalid JSON or out-of-range line numbers.
- **Untrusted Repo Handling:** Repository code and test outputs are wrapped in escaped XML tags (`<untrusted_repository_code>`, `<untrusted_tool_output>`) so prompt-injection text inside comments or READMEs is treated as data rather than instructions.

## Architecture

```mermaid
flowchart LR
    Client["CLI Client (client.py)"] -->|"HTTP / SSE (X-API-Key)"| API["FastAPI (app/main.py)"]
    API -->|"asyncpg + pgvector"| PG[("PostgreSQL 16")]
    API -->|"Chat (GPU) / Embed (CPU)"| Ollama["Ollama (qwen3.5:9b + nomic-embed-text)"]
    API -->|"docker run --network none"| Sandbox["Pytest Sandbox Container"]
    API -->|"RPUSH / GET"| Redis[("Redis 7")]
    Worker["Worker (app/worker.py)"] -->|"BLPOP / SET"| Redis
    Worker -->|"Structured JSON"| Ollama
```

More detail on design choices and trade-offs is in [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Tech Stack

- **Backend:** Python 3.13, FastAPI, Pydantic v2, HTTPX, SQLAlchemy (async)
- **Models (via Ollama):** `qwen3.5:9b` (`Q4_K_M`) for chat/tools/auditing, `nomic-embed-text` (768-dim, pinned to CPU so it does not evict the chat model from 8 GB VRAM)
- **Storage & Queue:** PostgreSQL 16 with `pgvector`, Redis 7 (`redis.asyncio`)
- **Sandboxing & Deployment:** Docker, Docker Compose
- **Testing:** `pytest` (62 tests, including an offline `LLM_BACKEND=fake` mode for CI)

## Getting Started

### Prerequisites

1. Docker Desktop (or Docker Engine with Compose)
2. Python 3.12+
3. [Ollama](https://ollama.com/) running locally with the chat and embedding models pulled:

```powershell
ollama pull qwen3.5:9b
ollama pull nomic-embed-text
```

### Option 1: Run with Docker Compose

1. Create a local `.env` file from the template and fill in `API_KEY`, `POSTGRES_PASSWORD`, and `HOST_REPOS_DIR` (the host folder containing repositories you want to index):

```powershell
Copy-Item .env.example .env
```

2. Build and start the stack (PostgreSQL, Redis, sandbox image, API, and worker):

```powershell
docker compose up -d --build
docker compose ps
```

3. Run the terminal client:

```powershell
$env:API_KEY = "<your-api-key-from-.env>"
python client.py
```

Example session inside `client.py` (`HOST_REPOS_DIR` is mounted read-only at `/repos` inside the containers):

```text
/index /repos/examples/vulnerable_app
Where is eval used in shop.py, and how should it be fixed?
Run the pytest suite and report whether all tests pass.
/scan
```

### Option 2: Run Locally in a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
docker build -f Dockerfile.sandbox -t codedesk-sandbox:latest .

# Start PostgreSQL (pgvector) and Redis in Docker
docker run -d --name codedesk-pg -e POSTGRES_USER=codedesk -e POSTGRES_PASSWORD=change-me -e POSTGRES_DB=codedesk -p 127.0.0.1:5433:5432 pgvector/pgvector:pg16
docker run -d --name codedesk-redis -p 127.0.0.1:6379:6379 redis:7-alpine
```

Start the API server (Terminal 1), background worker (Terminal 2), and client (Terminal 3):

```powershell
# Terminal 1
$env:MODEL = "qwen3.5:9b"
$env:EMBED_MODEL = "nomic-embed-text"
$env:API_KEY = "change-me-long-random-key"
$env:DATABASE_URL = "postgresql+asyncpg://codedesk:change-me@127.0.0.1:5433/codedesk"
$env:REDIS_URL = "redis://127.0.0.1:6379/0"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# Terminal 2
$env:MODEL = "qwen3.5:9b"
$env:REDIS_URL = "redis://127.0.0.1:6379/0"
.\.venv\Scripts\python.exe -m app.worker

# Terminal 3
$env:API_KEY = "change-me-long-random-key"
.\.venv\Scripts\python.exe client.py
```

## API Endpoints & Client Commands

| Client Command | Endpoint | Description |
| :--- | :--- | :--- |
| `/index <path>` | `POST /index` | Chunk and embed a repository into `pgvector` |
| `/repos` | `GET /repos` | List indexed repositories and chunk counts |
| `/repo <name\|off>` | - | Select active repository (or switch to plain chat) |
| `/agent <on\|off>` | `POST /chat` | Toggle tool-calling agent vs. single-shot RAG |
| `/steps <1-10>` | `POST /chat` | Set max tool-calling steps (default `6`) |
| `/fast` / `/deep` | `POST /chat` | Switch between direct answers and thinking mode |
| `/scan [repo]` | `POST /scan` | Queue a Redis security scan job (`202 Accepted`) |
| `/job <job_id>` | `GET /scan/{job_id}` | Check scan progress and validated JSON findings |
| - | `GET /health` | Health check (`{"status": "ok"}`) |

## Benchmarks (RTX 3070 Laptop 8 GB VRAM, i7-12700H, 16 GB RAM)

`benchmarks/benchmark.py` measures Time-To-First-Token (TTFT), decode `tok/s`, aggregate throughput, RAM/VRAM use, and CPU/GPU layer split (via `nvidia-smi`, `psutil`, and Ollama `/api/ps`). Request-level `num_ctx` is omitted during context tests so `OLLAMA_CONTEXT_LENGTH` is never overridden.

Selected results on `qwen3.5:9b` (`Q4_K_M`) from [`benchmarks/rtx3070_reference_report.md`](benchmarks/rtx3070_reference_report.md):

| Test | Context | Conc. | TTFT p50 | Decode `tok/s` | Aggregate `tok/s` | CPU / GPU Split | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `ctx_2048` | 2048 | 1 | 0.407s | 53.2 | 41.7 | 0.0% CPU / 100.0% GPU | Fits completely in 8 GB VRAM |
| `ctx_8192` | 8192 | 1 | 0.301s | 49.0 | 41.3 | 12.3% CPU / 87.7% GPU | Default setting used by the app |
| `ctx_32768` | 32768 | 1 | 0.403s | 26.8 | 23.6 | 22.1% CPU / 77.9% GPU | Larger KV cache spills layers to system RAM |
| `kv_f16` | 16384 | 1 | 0.344s | 36.0 | 31.1 | 16.3% CPU / 83.7% GPU | FP16 KV cache with Flash Attention |
| `kv_q8_0` | 16384 | 1 | 0.285s | 49.5 | 44.3 | 12.3% CPU / 87.7% GPU | ~35% faster decode, ~370 MB less RAM |
| `par2_conc4` | 4096 | 4 | 1.228s | 40.4 | 74.1 | 12.2% CPU / 87.8% GPU | `OLLAMA_NUM_PARALLEL=2` |
| `par4_conc4` | 4096 | 4 | 0.492s | 21.8 | 77.9 | 16.2% CPU / 83.8% GPU | `OLLAMA_NUM_PARALLEL=4`, much lower queue wait |

To run the benchmark suites locally:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.benchmark --suite context --contexts 2048,8192,16384,32768 --manage-ollama
.\.venv\Scripts\python.exe -m benchmarks.benchmark --suite kv --kv-context 16384 --manage-ollama
.\.venv\Scripts\python.exe -m benchmarks.benchmark --suite concurrency --parallel-slots 1,2,4 --concurrencies 1,4,8 --manage-ollama

# Optional 4-bit vs 8-bit comparison + 20 fixed evaluation questions
ollama pull qwen3.5:2b-q4_K_M
ollama pull qwen3.5:2b-q8_0
.\.venv\Scripts\python.exe -m benchmarks.benchmark --suite quant --model-q4 qwen3.5:2b-q4_K_M --model-q8 qwen3.5:2b-q8_0 --manage-ollama
```

## Running Tests

Setting `LLM_BACKEND=fake` switches `app/llm.py` to a deterministic local fake (`app/fake_llm.py`) so tests run offline without needing Ollama or a GPU:

```powershell
# Offline unit + fake-backend tests
.\.venv\Scripts\python.exe -m pytest tests/test_fake_backend.py tests/test_chat.py -v

# Full 62-test suite (requires running Postgres, Redis, and codedesk-sandbox image)
$env:TEST_POSTGRES_URL = "postgresql+asyncpg://codedesk:change-me@127.0.0.1:5433/codedesk"
.\.venv\Scripts\python.exe -m pytest -v
```

## Project Layout

- `app/main.py` - FastAPI app, lifespan checks, API-key auth, `/chat`, `/index`, `/repos`, `/scan`
- `app/llm.py` - Async Ollama client for streaming chat, batched embeddings, and JSON output
- `app/fake_llm.py` - Deterministic fake model backend (`LLM_BACKEND=fake`) for offline tests and CI
- `app/db.py` - SQLAlchemy async models and `pgvector` HNSW queries
- `app/rag.py` - Repository file walker, overlapping line chunker, symbol reranker, token budgeter
- `app/tools.py` - `search_code`, `read_file`, and Docker-sandboxed `run_tests`
- `app/agent.py` - Step-limited tool-calling loop
- `app/security.py` & `app/worker.py` - Pydantic schemas, retry loop, and Redis background worker
- `benchmarks/` - Benchmark runner, 20 fixed questions, and reference RTX 3070 report
- `examples/vulnerable_app/` - Small demo repo with intentional vulnerabilities for testing
- `tests/` - Unit, fake-model, and container integration tests
- `ARCHITECTURE.md` - Notes on design decisions and trade-offs


## License

MIT (`LICENSE`).
