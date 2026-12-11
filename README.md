# CodeDesk

CodeDesk is a local coding assistant backend built with FastAPI, Ollama, PostgreSQL (pgvector), Redis, and Docker.

I built this project to explore how a local LLM coding assistant works end to end on consumer hardware (an 8 GB VRAM laptop GPU): streaming chat, indexing source code for retrieval-augmented generation (RAG), running a tool-calling agent inside a restricted Docker sandbox, offloading repository security scans to a background worker, and benchmarking how context length and KV-cache precision affect speed and memory.

## What It Does

- **Streaming Chat API (`/chat`):** Async FastAPI endpoint using Server-Sent Events (SSE), API-key authentication, bounded conversation history, and `fast` / `deep` modes.
- **Code Search with Citations (`/index`, `/repos`):** Splits repository files into overlapping 50-line chunks, embeds them locally with `nomic-embed-text`, and stores them in PostgreSQL with pgvector. Combines vector similarity with identifier matching so answers cite exact `[file:start-end]` line ranges.
- **Tool-Calling Agent:** Uses `search_code`, `read_file`, and `run_tests` with a configurable step limit (default 6). File access is restricted to the indexed repository, and secret files like `.env` are blocked. Tests run inside a disposable Docker container with no network access, a read-only filesystem, resource limits, and a non-root user.
- **Queued Security Scan (`/scan`, `/scan/{job_id}`):** Scan jobs are queued in Redis (HTTP 202) so long scans don't block the API. A background worker audits files for common vulnerabilities, validates the JSON findings (file, line, severity, explanation, fix) with Pydantic, and retries automatically if the model returns invalid output.
- **Untrusted Repo Handling:** Repository code and test output are wrapped in clearly marked tags so prompt-injection text inside comments or READMEs is treated as data, not instructions.

## Architecture

```mermaid
flowchart LR
    Client["CLI / HTTP Client"] -->|"/chat, /index, /scan"| API["FastAPI Backend"]
    API -->|"vector search"| PG[("PostgreSQL 16<br/>+ pgvector")]
    API -->|"chat + embeddings"| Ollama["Ollama<br/>qwen3.5:9b + nomic-embed-text"]
    API -->|"run tests"| Sandbox["Docker Test<br/>Sandbox"]
    API -->|"queue jobs"| Redis[("Redis 7")]
    Worker["Security Worker"] -->|"take jobs"| Redis
    Worker -->|"audit files"| Ollama
```

More detail on design choices and trade-offs is in [ARCHITECTURE.md](ARCHITECTURE.md).

## Tech Stack

- **Backend:** Python 3.12+, FastAPI, Pydantic v2, HTTPX, SQLAlchemy (async)
- **Models (via Ollama):** `qwen3.5:9b` (Q4_K_M) for chat, tools and auditing; `nomic-embed-text` for embeddings, run on CPU so it doesn't push the chat model out of the 8 GB of VRAM
- **Storage & Queue:** PostgreSQL 16 with pgvector, Redis 7
- **Sandboxing & Deployment:** Docker, Docker Compose
- **Testing:** pytest (62 tests, including an offline fake-model mode for CI)

## Getting Started

### Prerequisites

- Docker Desktop (or Docker Engine with Compose)
- Python 3.12+
- [Ollama](https://ollama.com/) running locally with the models pulled:
  ```
  ollama pull qwen3.5:9b
  ollama pull nomic-embed-text
  ```

### Option 1: Run with Docker Compose

1. Create a local `.env` file from the template and fill in `API_KEY`, `POSTGRES_PASSWORD`, and `HOST_REPOS_DIR` (the host folder containing the repositories you want to index):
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

Example session inside `client.py` (`HOST_REPOS_DIR` is mounted read-only at `/repos`):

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
| `/index <path>` | `POST /index` | Chunk and embed a repository into pgvector |
| `/repos` | `GET /repos` | List indexed repositories and chunk counts |
| `/repo <name\|off>` | — | Select the active repository (or switch to plain chat) |
| `/agent <on\|off>` | `POST /chat` | Toggle the tool-calling agent vs. single-shot RAG |
| `/steps <1-10>` | `POST /chat` | Set max tool-calling steps (default 6) |
| `/fast` / `/deep` | `POST /chat` | Switch between direct answers and thinking mode |
| `/scan [repo]` | `POST /scan` | Queue a security scan job (202 Accepted) |
| `/job <job_id>` | `GET /scan/{job_id}` | Check scan progress and findings |
| — | `GET /health` | Health check (`{"status": "ok"}`) |

## Benchmarks

Measured on an RTX 3070 Laptop GPU (8 GB VRAM), i7-12700H, 16 GB RAM, with `qwen3.5:9b` (Q4_K_M). `benchmarks/benchmark.py` measures time to first token (TTFT), decode speed, and memory use.

| Test | Context | TTFT p50 | Decode tok/s | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `ctx_2048` | 2048 | 0.407s | 53.2 | Fits completely in 8 GB VRAM |
| `ctx_32768` | 32768 | 0.403s | 26.8 | Larger KV cache spills into system RAM, halving decode speed |
| `kv_q8_0` | 16384 | 0.285s | 49.5 | 8-bit KV cache: ~37% faster decode than FP16 (36.0 tok/s) |

Full results are in [benchmarks/rtx3070_reference_report.md](benchmarks/rtx3070_reference_report.md).

To run the benchmarks locally:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.benchmark --suite context --contexts 2048,8192,16384,32768 --manage-ollama
.\.venv\Scripts\python.exe -m benchmarks.benchmark --suite kv --kv-context 16384 --manage-ollama
```

## Running Tests

Setting `LLM_BACKEND=fake` switches to a deterministic fake model, so tests run offline without Ollama or a GPU:

```powershell
# Offline unit + fake-backend tests
.\.venv\Scripts\python.exe -m pytest tests/test_fake_backend.py tests/test_chat.py -v

# Full 62-test suite (requires running Postgres, Redis, and the codedesk-sandbox image)
$env:TEST_POSTGRES_URL = "postgresql+asyncpg://codedesk:change-me@127.0.0.1:5433/codedesk"
.\.venv\Scripts\python.exe -m pytest -v
```

## Project Layout

```text
app/main.py                  FastAPI app, API-key auth, /chat, /index, /repos, /scan
app/llm.py                   Ollama client for streaming chat, embeddings, and JSON output
app/fake_llm.py              Fake model backend for offline tests and CI
app/db.py                    Database models and pgvector queries
app/rag.py                   File walker, line chunker, reranker, context budgeting
app/tools.py                 search_code, read_file, and sandboxed run_tests
app/agent.py                 Step-limited tool-calling loop
app/security.py, worker.py   Scan schemas, retry loop, and Redis background worker
benchmarks/                  Benchmark runner and RTX 3070 reference report
examples/vulnerable_app/     Demo repo with intentional vulnerabilities
tests/                       Unit, fake-model, and container integration tests
ARCHITECTURE.md              Design decisions and trade-offs
```

## License

MIT, see [LICENSE](LICENSE).
