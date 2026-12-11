import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
import secrets
import time
from typing import Any, Literal
import uuid

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app import agent, db, llm, rag, security


def _configure_logger() -> logging.Logger:
    logger = logging.getLogger("codedesk")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
        )
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


log = _configure_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    for name in ("API_KEY", "MODEL", "DATABASE_URL"):
        value = os.getenv(name, "").strip()
        if not value:
            raise RuntimeError(f"Set a non-empty {name} environment variable")

    db_url = os.environ["DATABASE_URL"].strip()
    if not db.is_postgres_url(db_url) and os.getenv("ALLOW_SQLITE_FOR_TESTS") != "1":
        raise RuntimeError(
            "DATABASE_URL must be a PostgreSQL URL (e.g. postgresql+asyncpg://user:pass@127.0.0.1:5432/codedesk)"
        )

    llm.parse_num_ctx()
    try:
        await db.init_db()
    except Exception as exc:
        await db.close_db()
        raise RuntimeError(
            f"Failed to initialize PostgreSQL/pgvector ({exc}). "
            "Check DATABASE_URL and ensure your pgvector container is running."
        ) from exc

    llm.init_client()
    log.info(
        "CodeDesk started (model=%s, embed_model=%s)",
        os.environ["MODEL"].strip(),
        os.getenv("EMBED_MODEL", llm.DEFAULT_EMBED_MODEL).strip(),
    )
    try:
        yield
    finally:
        await security.close_redis()
        await llm.close_client()
        await db.close_db()


app = FastAPI(title="CodeDesk", lifespan=lifespan)


def require_key(x_api_key: str = Header(default="")) -> None:
    expected = os.environ["API_KEY"]
    if not x_api_key:
        raise HTTPException(status_code=401, detail="Missing X-API-Key header")
    if not secrets.compare_digest(x_api_key.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid API key")


class IndexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repo_path: str = Field(min_length=1, max_length=1024)


class ScanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repo: str = Field(min_length=1, max_length=255, pattern=r"^[A-Za-z0-9._-]+$")
    include_tests: bool = False


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=8000)
    mode: Literal["fast", "deep"] = "fast"
    conversation_id: uuid.UUID | None = None
    repo: str | None = Field(
        default=None,
        min_length=1,
        max_length=255,
        pattern=r"^[A-Za-z0-9._-]+$",
    )
    top_k: int = Field(default=5, ge=1, le=12)
    agent: bool = False
    max_steps: int = Field(default=6, ge=1, le=10)
    use_server_ctx: bool = False

    @field_validator("message")
    @classmethod
    def reject_blank_message(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message must not be empty or whitespace only")
        return value


def sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/repos", dependencies=[Depends(require_key)])
async def get_repos() -> dict[str, Any]:
    return {"repos": await db.list_repos()}


@app.post("/index", dependencies=[Depends(require_key)])
async def index_repository(request: IndexRequest) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        repo_name, repo_root = rag.validate_repo_path(request.repo_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    log.info("index.start repo=%s path=%s", repo_name, repo_root)
    files_indexed, chunks = rag.chunk_repository(repo_root)
    if not chunks:
        raise HTTPException(
            status_code=400,
            detail=f"No indexable text/code files found in {repo_root}",
        )

    try:
        vectors = await llm.embed_texts(
            [chunk.embedding_text() for chunk in chunks], kind="document"
        )
    except llm.LLMError as exc:
        log.warning("index.embed_error repo=%s detail=%s", repo_name, exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    stored = await db.replace_repo_chunks(
        repo_name, chunks, vectors, root_path=str(repo_root)
    )
    elapsed = round(time.perf_counter() - started, 2)
    log.info(
        "index.done repo=%s files=%d chunks=%d elapsed=%.2fs",
        repo_name,
        files_indexed,
        stored,
        elapsed,
    )
    return {
        "repo": repo_name,
        "repo_path": str(repo_root),
        "files_indexed": files_indexed,
        "chunks_indexed": stored,
        "elapsed_seconds": elapsed,
    }


@app.post(
    "/scan",
    status_code=202,
    response_model=security.ScanJobStatus,
    dependencies=[Depends(require_key)],
)
async def start_security_scan(request: ScanRequest) -> security.ScanJobStatus:
    registered_root = await db.get_repo_path(request.repo)
    if not registered_root:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Repository '{request.repo}' is not registered yet. "
                "Index it first with POST /index (or '/index <path>' in client.py)."
            ),
        )
    try:
        _, validated_root = rag.validate_repo_path(registered_root)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        job = await security.enqueue_scan_job(
            security.get_redis(),
            repo=request.repo,
            repo_root=str(validated_root),
            include_tests=request.include_tests,
        )
    except security.QueueUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    log.info(
        "scan.enqueued job_id=%s repo=%s include_tests=%s",
        job.job_id,
        request.repo,
        request.include_tests,
    )
    return job


@app.get(
    "/scan/{job_id}",
    response_model=security.ScanJobStatus,
    dependencies=[Depends(require_key)],
)
async def get_security_scan_status(job_id: uuid.UUID) -> security.ScanJobStatus:
    try:
        job = await security.get_scan_job(security.get_redis(), str(job_id))
    except security.QueueUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if job is None:
        raise HTTPException(status_code=404, detail=f"Scan job '{job_id}' was not found")
    return job


@app.post("/chat", dependencies=[Depends(require_key)])
async def chat(request: ChatRequest) -> StreamingResponse:
    request_id = uuid.uuid4().hex[:8]
    conversation_id = str(request.conversation_id or uuid.uuid4())
    prior_messages = await db.history(conversation_id)
    num_ctx = llm.parse_num_ctx(use_server_ctx=request.use_server_ctx)

    log.info(
        "chat.start req=%s conv=%s mode=%s repo=%s agent=%s history_msgs=%d prompt_chars=%d",
        request_id,
        conversation_id,
        request.mode,
        request.repo or "-",
        request.agent,
        len(prior_messages),
        len(request.message),
    )

    async def events():
        yield sse(
            "start",
            {
                "conversation_id": conversation_id,
                "mode": request.mode,
                "repo": request.repo,
                "agent": request.agent,
            },
        )
        started = time.perf_counter()
        first_token: float | None = None
        answer: list[str] = []
        final: dict[str, Any] = {}
        kept_chunks: list[dict[str, Any]] = []
        est_tokens = 0

        try:
            if request.agent:
                if not request.repo:
                    raise llm.LLMError(
                        "Agent mode requires an active repository. Run '/index <path>' or pass 'repo'."
                    )
                if await db.repo_chunk_count(request.repo) == 0:
                    raise llm.LLMError(
                        f"Repository '{request.repo}' is not indexed yet. Run POST /index first."
                    )
                registered_root = await db.get_repo_path(request.repo)
                if not registered_root:
                    raise llm.LLMError(
                        f"Repository '{request.repo}' has no registered root path yet. "
                        "Re-run '/index <path>' once to enable agent tools."
                    )
                _, validated_root = rag.validate_repo_path(registered_root)

                agent_stats: dict[str, Any] = {}
                async for ev_name, ev_data in agent.run_agent_stream(
                    request_id=request_id,
                    repo_name=request.repo,
                    repo_root=Path(validated_root),
                    history=prior_messages,
                    question=request.message,
                    think=request.mode == "deep",
                    max_steps=request.max_steps,
                    num_ctx=num_ctx,
                ):
                    if ev_name == "agent_complete":
                        agent_stats = ev_data
                    else:
                        yield sse(ev_name, ev_data)

                await db.save_turn(
                    conversation_id, request.message, agent_stats.get("answer", "")
                )
                total_seconds = time.perf_counter() - started
                eval_count = int(agent_stats.get("eval_count") or 0)
                eval_sec = (agent_stats.get("eval_duration_ns") or 0) / 1e9
                tps = round(eval_count / eval_sec, 1) if eval_sec > 0 else None
                ttft = float(agent_stats.get("first_token_seconds") or 0.0)

                log.info(
                    "chat.done req=%s conv=%s mode=%s repo=%s agent=True steps=%s tools=%s ttft=%.2fs tokens=%d tps=%s total=%.2fs",
                    request_id,
                    conversation_id,
                    request.mode,
                    request.repo,
                    agent_stats.get("steps_used"),
                    agent_stats.get("tool_calls"),
                    ttft,
                    eval_count,
                    tps,
                    total_seconds,
                )
                yield sse(
                    "done",
                    {
                        "first_token_seconds": ttft,
                        "tokens_per_second": tps,
                        "eval_count": eval_count,
                        "prompt_eval_count": agent_stats.get("prompt_eval_count"),
                        "estimated_input_tokens": agent_stats.get("estimated_input_tokens"),
                        "steps_used": agent_stats.get("steps_used"),
                        "tool_calls": agent_stats.get("tool_calls"),
                        "step_limit_reached": agent_stats.get("step_limit_reached", False),
                    },
                )
                return

            if request.repo:
                if await db.repo_chunk_count(request.repo) == 0:
                    raise llm.LLMError(
                        f"Repository '{request.repo}' is not indexed yet. "
                        "Index it first with POST /index (or '/index <path>' in client.py)."
                    )
                query_vec = (await llm.embed_texts([request.message], kind="query"))[0]
                retrieved = await db.search_chunks(
                    request.repo,
                    query_vec,
                    top_k=request.top_k,
                    query_text=request.message,
                )
                messages, kept_chunks, est_tokens = rag.build_prompt_messages(
                    prior_messages, request.message, retrieved, num_ctx
                )
                yield sse(
                    "sources",
                    {
                        "repo": request.repo,
                        "sources": [
                            {
                                "file_path": c["file_path"],
                                "start_line": c["start_line"],
                                "end_line": c["end_line"],
                                "score": c["score"],
                            }
                            for c in kept_chunks
                        ],
                    },
                )
            else:
                messages, kept_chunks, est_tokens = rag.build_prompt_messages(
                    prior_messages, request.message, None, num_ctx
                )

            chat_stream = (
                llm.stream_chat(messages, think=request.mode == "deep", use_server_ctx=True)
                if request.use_server_ctx
                else llm.stream_chat(messages, think=request.mode == "deep")
            )
            async for chunk in chat_stream:
                message = chunk.get("message", {})
                thinking_piece = message.get("thinking") or ""
                content_piece = message.get("content") or ""

                if first_token is None and (thinking_piece or content_piece):
                    first_token = time.perf_counter() - started
                if thinking_piece:
                    yield sse("thinking", {"text": thinking_piece})
                if content_piece:
                    answer.append(content_piece)
                    yield sse("token", {"text": content_piece})
                if chunk.get("done"):
                    final = chunk

            if not final:
                raise llm.LLMError("Model stream ended unexpectedly before completion.")

            await db.save_turn(conversation_id, request.message, "".join(answer))
        except asyncio.CancelledError:
            log.info("chat.cancelled req=%s conv=%s", request_id, conversation_id)
            raise
        except llm.LLMError as exc:
            log.warning("chat.llm_error req=%s conv=%s detail=%s", request_id, conversation_id, exc)
            yield sse("error", {"detail": str(exc)})
            return
        except Exception:
            log.exception("chat.unexpected_error req=%s conv=%s", request_id, conversation_id)
            yield sse("error", {"detail": "Internal server error, see server log"})
            return

        total_seconds = time.perf_counter() - started
        eval_count = int(final.get("eval_count") or 0)
        eval_seconds = (final.get("eval_duration") or 0) / 1e9
        tps = round(eval_count / eval_seconds, 1) if eval_seconds > 0 else None
        ttft = round(first_token or 0.0, 2)

        log.info(
            "chat.done req=%s conv=%s mode=%s repo=%s sources=%d est_in=%d ttft=%.2fs tokens=%d tps=%s total=%.2fs",
            request_id,
            conversation_id,
            request.mode,
            request.repo or "-",
            len(kept_chunks),
            est_tokens,
            ttft,
            eval_count,
            tps,
            total_seconds,
        )
        yield sse(
            "done",
            {
                "first_token_seconds": ttft,
                "tokens_per_second": tps,
                "eval_count": eval_count,
                "prompt_eval_count": final.get("prompt_eval_count"),
                "estimated_input_tokens": est_tokens,
                "sources_used": len(kept_chunks),
            },
        )

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
