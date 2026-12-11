# Architecture Notes

These notes document the main design decisions behind CodeDesk and the trade-offs encountered while building it on an 8 GB VRAM laptop GPU (Intel i7-12700H, 16 GB RAM, RTX 3070 Laptop GPU).

## System Diagram

```mermaid
flowchart LR
    Client["CLI / HTTP Client (X-API-Key)"] -->|"POST /chat (SSE)\nPOST /index\nPOST /scan"| API["FastAPI API (app/main.py)"]
    API -->|"asyncpg + HNSW (<=>)"| PG[("PostgreSQL 16 + pgvector")]
    API -->|"stream_chat / embed_texts"| Ollama["Ollama\nqwen3.5:9b (GPU)\nnomic-embed-text (CPU)"]
    API -->|"docker run --network none\n--read-only --user 10001"| Sandbox["Pytest Docker Sandbox"]
    API -->|"RPUSH / GET job"| Redis[("Redis 7")]
    Worker["Security Worker (app/worker.py)"] -->|"BLPOP / SET progress"| Redis
    Worker -->|"chat_json (Schema + Retry)"| Ollama
```

## Design Decisions

### 1. SSE (`text/event-stream`) Instead of WebSockets (`app/main.py`)
- `POST /chat` streams typed Server-Sent Events (`start`, `sources`, `thinking`, `tool_call`, `tool_result`, `token`, `done`, `error`) over standard HTTP with `Cache-Control: no-cache` and `X-Accel-Buffering: no`.
- Because each turn only needs one-way streaming from server to client, SSE is simpler than WebSockets and works naturally with regular HTTP headers (`X-API-Key`), timeouts, and reverse proxies.
- Trade-off: once the first SSE event flushes HTTP `200 OK`, mid-stream failures cannot change the status code to `502`, so clients handle `event: error` frames explicitly (and failed turns are not saved to database history).

### 2. Keeping `qwen3.5:9b` on GPU and `nomic-embed-text` on CPU (`app/llm.py`)
- `qwen3.5:9b` (`Q4_K_M`, ~6.4 GB) uses nearly all available VRAM on an 8 GB laptop GPU once Windows display overhead is counted.
- During early testing, running `nomic-embed-text` (274 MB) on the GPU caused Ollama to evict `qwen3.5:9b` on every RAG query, adding ~13 seconds of model-reload time (`TTFT = 16.45s`).
- Passing `options.num_gpu = 0` (`EMBED_NUM_GPU=0`) runs the small 137M embedding model on CPU (~389 MB RAM) while keeping `qwen3.5:9b` loaded in VRAM (`TTFT` dropped to `2.08-3.52s`).
- Defaulting to `127.0.0.1:11434` rather than `localhost:11434` also avoids a 1-2 second IPv6 (`[::1]`) fallback delay on Windows.

### 3. Hybrid `pgvector` Search and Prompt Budgeting (`app/db.py`, `app/rag.py`)
- **HNSW over IVFFlat:** `init_db()` creates an HNSW cosine index (`vector_cosine_ops`). IVFFlat builds k-means clusters when the index is created, which works poorly if created on an empty table at startup; HNSW updates incrementally as rows are inserted.
- **Transactional re-indexing:** `replace_repo_chunks()` runs `DELETE` and `INSERT` in a single transaction so concurrent queries keep seeing the old index until the new one commits.
- **Line-numbered chunks:** Source files are split into 50-line chunks with a 10-line overlap and a 2,400-character limit (fitting inside `nomic-embed-text`'s 2,048-token window). Prefixing every line with its 1-based line number (`73 | def require_key...`) stopped the model from miscounting line numbers inside 50-line blocks.
- **Hybrid reranking:** Pure vector similarity sometimes ranked short files ahead of exact function definitions. Fetching `4 * top_k` candidates from `pgvector` and adding a lexical boost for exact query identifiers and `def`/`class` matches improved retrieval accuracy on code symbols.
- **Token budget:** `build_prompt_messages()` reserves output tokens first (`min(2048, num_ctx // 4)`), caps code snippets to 65% of remaining input tokens, and trims the oldest chat turns first. Only the raw user question (not the retrieved code block) is stored in `messages` history.

### 4. Tool-Calling Agent and Docker Test Sandbox (`app/agent.py`, `app/tools.py`)
- **RAG vs. Agent:** Single-shot RAG (`agent=False`) answers in one model call, while agent mode (`agent=True`, `max_steps=6`) can chain `search_code`, `read_file`, and `run_tests`. If `max_steps` is reached, one final call with `tools=None` summarizes what was found so far rather than looping indefinitely.
- **Path confinement:** Tools do not accept arbitrary host root paths from the model. `POST /index` registers a validated `root_path` in PostgreSQL, and `resolve_safe_repo_path()` blocks `..`, absolute/drive-letter paths, symlinks, `.git`/`.venv`, and secret files (`.env*`, `*.key`, `*.pem`, `*.db`).
- **Container isolation (`Dockerfile.sandbox`):** `run_tests` executes `pytest` with `--rm`, `--network none`, `-v <repo>:/workspace:ro`, `--read-only`, `--tmpfs /tmp:rw,noexec,nosuid,size=64m`, `--cpus 1.0`, `--memory 512m --memory-swap 512m`, `--pids-limit 64`, `--cap-drop ALL`, `--security-opt no-new-privileges`, and `--user 10001:10001`.
- **Timeout cleanup:** Killing the `docker run` CLI process on timeout leaves the container running in the daemon, so `tool_run_tests()` gives each run a container name and runs `docker rm -f` if `TimeoutExpired` is raised.
- **`docker.sock` trade-off in Compose:** In `docker-compose.yml`, `api` mounts `/var/run/docker.sock` to spawn sibling test containers (while `worker` runs as UID `10001` without `docker.sock`). For a multi-tenant cloud setup, `docker.sock` should be replaced by a restricted socket proxy, rootless containers, or microVMs (gVisor/Firecracker).

### 5. Handling Untrusted Repository Content (`app/rag.py`, `app/tools.py`, `app/security.py`)
- Comments, docstrings, or test logs inside an unfamiliar repository can contain prompt-injection strings (for example, telling the assistant to ignore vulnerabilities or read `../.env`).
- Mitigations used here:
  1. Retrieved code and tool outputs are wrapped in `<untrusted_repository_code>` / `<untrusted_tool_output>` tags, and literal closing tags inside file text are escaped so files cannot break out of the wrapper.
  2. System prompts instruct the model to treat everything inside those tags strictly as passive data.
  3. Tool boundaries are enforced in Python (`app/tools.py`) rather than relying on prompt rules alone, and secrets (`API_KEY`, `DATABASE_URL`) are never placed in prompts.

### 6. Redis Job Queue and Pydantic Retry Loop (`app/security.py`, `app/worker.py`)
- Scanning a repository takes multiple LLM calls and would block an HTTP request. `POST /scan` stores a job record in Redis (`EX 86400`), pushes the job ID to `codedesk:scan:queue` (`RPUSH`), and returns `202 Accepted`.
- We used `redis.asyncio` (`BLPOP`) directly instead of `rq` because `rq` depends on Unix `os.fork()` and `SIGALRM`, which do not work natively on Windows. (In a multi-worker production deployment where a worker crash mid-scan must be retried automatically, `BLPOP` can be upgraded to `BLMOVE` with a processing list and visibility timeout.)
- Even with Ollama's JSON Schema output (`format=SCAN_JSON_SCHEMA`, `temperature=0.0`), grammar rules do not check semantic constraints like `1 <= line <= max_line` or matching filenames. Validating with Pydantic and feeding the validation error back to the model for up to 2 retries ensures bad JSON never reaches the client.

### 7. Hardware Benchmark Takeaways (`benchmarks/benchmark.py`)
- Full 16-run data is in [`benchmarks/rtx3070_reference_report.md`](benchmarks/rtx3070_reference_report.md):
  - **Context window (`NUM_CTX=8192` default):** At `2048` context, `qwen3.5:9b` fits `100% GPU` (`53.2 tok/s`). At `8192` context it stays `87.7% GPU` (`49.0 tok/s`). At `32768` context `22.1%` spills to DDR5 RAM and decode drops to `26.8 tok/s`.
  - **`q8_0` KV cache (`OLLAMA_FLASH_ATTENTION=1`):** At `16384` context, quantising the KV cache from `f16` to `q8_0` freed enough memory to keep 4% more weights on the GPU and increased decode speed by ~35% (`36.0 -> 48.7-49.5 tok/s`).
  - **Concurrency (`OLLAMA_NUM_PARALLEL`):** For 4 concurrent requests, `NUM_PARALLEL=2` raised aggregate throughput from `54.3` to `74.1 tok/s` while keeping single-stream speed at `40.4 tok/s`.

### 8. Deterministic Fake Backend (`app/fake_llm.py`)
- Setting `LLM_BACKEND=fake` replaces live Ollama calls with deterministic hashed embeddings, a simple tool-calling sequence, and regex vulnerability rules. This lets `tests/test_fake_backend.py` and GitHub Actions CI exercise the real application code end to end without a GPU.
