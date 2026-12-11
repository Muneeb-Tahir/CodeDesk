from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
from typing import Any

import httpx

from app import fake_llm

# Use 127.0.0.1 instead of localhost by default: on Windows, Ollama binds to IPv4
# 127.0.0.1:11434, while "localhost" tries IPv6 [::1] first and adds ~1-2s of latency.
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"


def resolve_ollama_url() -> str:
    raw = os.getenv("OLLAMA_URL", DEFAULT_OLLAMA_URL).strip().rstrip("/")
    if "host.docker.internal" in raw and not Path("/.dockerenv").exists():
        return raw.replace("host.docker.internal", "127.0.0.1")
    return raw
DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_TIMEOUT = httpx.Timeout(300.0, connect=5.0)

_client: httpx.AsyncClient | None = None


class LLMError(Exception):
    """Actionable, safe-to-display error raised when the Ollama request fails."""


def use_fake_backend() -> bool:
    """LLM_BACKEND=fake routes every model call to the deterministic offline fake."""
    return os.getenv("LLM_BACKEND", "ollama").strip().lower() == "fake"


def parse_num_ctx(use_server_ctx: bool = False) -> int | None:
    """Resolve the request-level num_ctx option.

    - use_server_ctx=True or NUM_CTX in ('0', 'server'): omits options.num_ctx so
      Ollama's OLLAMA_CONTEXT_LENGTH applies without being overridden.
    - NUM_CTX unset while OLLAMA_CONTEXT_LENGTH is set: omits options.num_ctx.
    - NUM_CTX unset otherwise: defaults to 8192 (safe for an 8 GB VRAM GPU).
    - Positive integer: passes options.num_ctx explicitly.
    """
    if use_server_ctx:
        return None
    raw = os.getenv("NUM_CTX")
    if raw is None or raw.strip() == "":
        if os.getenv("OLLAMA_CONTEXT_LENGTH", "").strip():
            return None
        return 8192
    cleaned = raw.strip().lower()
    if cleaned in ("0", "server"):
        return None
    try:
        value = int(cleaned)
    except ValueError as exc:
        raise RuntimeError(f"NUM_CTX must be a positive integer or '0', got {raw!r}") from exc
    if value < 0:
        raise RuntimeError(f"NUM_CTX must be non-negative, got {value}")
    return value


def init_client() -> None:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(timeout=DEFAULT_TIMEOUT)


async def close_client() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


@asynccontextmanager
async def _borrow_client() -> AsyncIterator[httpx.AsyncClient]:
    if _client is not None:
        yield _client
        return
    async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT) as temp_client:
        yield temp_client


def _extract_ollama_error(body_bytes: bytes) -> str:
    text = body_bytes.decode("utf-8", errors="replace").strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and "error" in parsed:
            return str(parsed["error"])
    except json.JSONDecodeError:
        pass
    return text or "empty error response"


async def embed_texts(
    texts: list[str],
    batch_size: int = 16,
    kind: str = "document",
) -> list[list[float]]:
    """Embed a list of strings in batches using Ollama's local /api/embed endpoint.

    - Applies official 'search_document: ' / 'search_query: ' task prefixes for nomic-embed models.
    - EMBED_NUM_GPU defaults to 0 (CPU) so the small embedding model does not compete with
      qwen3.5:9b for scarce VRAM on an 8 GB GPU.
    """
    if not texts:
        return []
    if use_fake_backend():
        return await fake_llm.embed_texts(texts, int(os.getenv("EMBED_DIM", "768")))

    ollama_url = resolve_ollama_url()
    embed_model = os.getenv("EMBED_MODEL", DEFAULT_EMBED_MODEL).strip()
    expected_dim = int(os.getenv("EMBED_DIM", "768"))
    embed_num_gpu = int(os.getenv("EMBED_NUM_GPU", "0"))

    if "nomic-embed" in embed_model.lower():
        prefix = "search_query: " if kind == "query" else "search_document: "
        prepared_texts = [f"{prefix}{t}" for t in texts]
    else:
        prepared_texts = texts

    all_vectors: list[list[float]] = []

    try:
        async with _borrow_client() as client:
            for start in range(0, len(prepared_texts), batch_size):
                batch = prepared_texts[start : start + batch_size]
                payload = {
                    "model": embed_model,
                    "input": batch,
                    "options": {"num_gpu": embed_num_gpu},
                }
                response = await client.post(f"{ollama_url}/api/embed", json=payload)
                if response.status_code != 200:
                    detail = _extract_ollama_error(response.content)
                    if response.status_code == 404:
                        raise LLMError(
                            f"Embedding model '{embed_model}' was not found in Ollama ({detail}). "
                            f"Run 'ollama pull {embed_model}'."
                        )
                    raise LLMError(
                        f"Ollama /api/embed returned HTTP {response.status_code}: {detail}"
                    )

                data = response.json()
                vectors = data.get("embeddings")
                if not isinstance(vectors, list) or len(vectors) != len(batch):
                    raise LLMError("Ollama /api/embed returned an unexpected response shape.")
                for vec in vectors:
                    if len(vec) != expected_dim:
                        raise LLMError(
                            f"Embedding dimension mismatch: model '{embed_model}' returned "
                            f"{len(vec)} floats, but EMBED_DIM={expected_dim}."
                        )
                all_vectors.extend(vectors)
    except httpx.ConnectError as exc:
        raise LLMError(
            f"Cannot connect to Ollama at {ollama_url}. Make sure Ollama is running ('ollama serve')."
        ) from exc
    except httpx.TimeoutException as exc:
        raise LLMError("Timed out waiting for Ollama embeddings.") from exc
    except httpx.HTTPError as exc:
        raise LLMError(f"HTTP communication error with Ollama /api/embed: {exc}") from exc

    return all_vectors


async def chat_json(
    messages: list[dict[str, Any]],
    schema: dict[str, Any] | None = None,
) -> str:
    """Run a deterministic non-streaming /api/chat call requesting JSON output."""
    if use_fake_backend():
        return await fake_llm.chat_json(messages, schema)
    ollama_url = resolve_ollama_url()
    model = os.environ["MODEL"].strip()
    num_ctx = parse_num_ctx()

    options: dict[str, Any] = {"temperature": 0.0}
    if num_ctx is not None:
        options["num_ctx"] = num_ctx

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "format": schema if schema is not None else "json",
        "options": options,
    }

    try:
        async with _borrow_client() as client:
            response = await client.post(f"{ollama_url}/api/chat", json=payload)
            if response.status_code != 200:
                detail = _extract_ollama_error(response.content)
                if response.status_code == 404:
                    raise LLMError(
                        f"Model '{model}' was not found in Ollama ({detail}). "
                        f"Check 'ollama list' or run 'ollama pull {model}'."
                    )
                raise LLMError(f"Ollama returned HTTP {response.status_code}: {detail}")

            data = response.json()
            if "error" in data:
                raise LLMError(f"Ollama error: {data['error']}")
            return str(data.get("message", {}).get("content") or "")
    except httpx.ConnectError as exc:
        raise LLMError(
            f"Cannot connect to Ollama at {ollama_url}. Make sure Ollama is running ('ollama serve')."
        ) from exc
    except httpx.TimeoutException as exc:
        raise LLMError("Timed out waiting for Ollama JSON response.") from exc
    except httpx.HTTPError as exc:
        raise LLMError(f"HTTP communication error with Ollama: {exc}") from exc


async def stream_chat(
    messages: list[dict[str, Any]],
    think: bool,
    tools: list[dict[str, Any]] | None = None,
    use_server_ctx: bool = False,
) -> AsyncIterator[dict[str, Any]]:
    """Yield the NDJSON chunks that Ollama streams back from /api/chat."""
    if use_fake_backend():
        async for fake_chunk in fake_llm.stream_chat(messages, think, tools):
            yield fake_chunk
        return
    ollama_url = resolve_ollama_url()
    model = os.environ["MODEL"].strip()
    num_ctx = parse_num_ctx(use_server_ctx=use_server_ctx)

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "think": think,
    }
    if tools:
        payload["tools"] = tools
    if num_ctx is not None:
        payload["options"] = {"num_ctx": num_ctx}

    try:
        async with _borrow_client() as client:
            async with client.stream("POST", f"{ollama_url}/api/chat", json=payload) as response:
                if response.status_code != 200:
                    detail = _extract_ollama_error(await response.aread())
                    if response.status_code == 404:
                        raise LLMError(
                            f"Model '{model}' was not found in Ollama ({detail}). "
                            f"Check 'ollama list' or run 'ollama pull {model}'."
                        )
                    if response.status_code == 400 and "think" in detail.lower():
                        raise LLMError(
                            f"Model '{model}' rejected thinking={think} ({detail}). "
                            "Check 'ollama show' or switch to 'fast' mode."
                        )
                    raise LLMError(f"Ollama returned HTTP {response.status_code}: {detail}")

                async for line in response.aiter_lines():
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise LLMError("Received malformed JSON chunk from Ollama.") from exc
                    if "error" in chunk:
                        raise LLMError(f"Ollama error: {chunk['error']}")
                    yield chunk
    except httpx.ConnectError as exc:
        raise LLMError(
            f"Cannot connect to Ollama at {ollama_url}. Make sure Ollama is running ('ollama serve')."
        ) from exc
    except httpx.TimeoutException as exc:
        raise LLMError(
            "Timed out waiting for Ollama. The model may still be loading into GPU memory."
        ) from exc
    except httpx.HTTPError as exc:
        raise LLMError(f"HTTP communication error with Ollama: {exc}") from exc
