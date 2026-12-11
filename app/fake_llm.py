"""Deterministic fake model backend (LLM_BACKEND=fake).

Lets the whole system (API, RAG, agent, security worker) run offline in tests and CI
without Ollama or a GPU. Behaviour is rule-based and fully reproducible:

- embed_texts: hashed bag-of-identifiers vectors (similar code -> similar vectors)
- stream_chat: calls search_code once when tools are offered, then answers with a
  citation taken from the tool output or the RAG snippets
- chat_json: regex security rules that emit schema-valid findings
"""

from collections.abc import AsyncIterator
import hashlib
import json
import math
import re
from typing import Any

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TOOL_FILE_RE = re.compile(r"File: (.+?) \(lines (\d+)-(\d+)")
_SNIPPET_RE = re.compile(r'<snippet file="([^"]+)" lines="(\d+)-(\d+)">')
_SCAN_HEADER_RE = re.compile(r'<untrusted_repository_code file="([^"]+)" lines="(\d+)-(\d+)">')
_NUMBERED_LINE_RE = re.compile(r"^(\d+) \| (.*)$")

SECURITY_RULES: list[tuple[re.Pattern[str], str, str, str]] = [
    (
        re.compile(r"\beval\s*\(|\bexec\s*\("),
        "critical",
        "eval()/exec() runs arbitrary Python code built from input (code injection).",
        "Remove eval/exec; parse input with ast.literal_eval or an explicit parser.",
    ),
    (
        re.compile(r"shell\s*=\s*True"),
        "critical",
        "subprocess with shell=True lets input inject extra shell commands.",
        "Pass an argument list with shell=False and validate allowed values.",
    ),
    (
        re.compile(r"\.execute\(\s*(f[\"']|[\"'].*[\"']\s*(\+|%))"),
        "high",
        "SQL is built with string formatting, enabling SQL injection.",
        "Use parameterized queries with bound placeholders.",
    ),
    (
        re.compile(r"pickle\.loads?\(|yaml\.load\((?!.*SafeLoader)"),
        "high",
        "Unsafe deserialization of untrusted data can execute code.",
        "Use json or yaml.safe_load instead of pickle/yaml.load.",
    ),
    (
        re.compile(r"(?i)\b\w*(password|secret|api_key|token)\w*\s*=\s*[\"'][^\"']{8,}[\"']"),
        "medium",
        "A credential appears to be hardcoded in source code.",
        "Load secrets from environment variables or a secret manager.",
    ),
]


def _tokens(text: str) -> list[str]:
    out: list[str] = []
    for tok in _TOKEN_RE.findall(text.lower()):
        out.append(tok)
        if "_" in tok:
            out.extend(part for part in tok.split("_") if len(part) > 1)
    return out


def embed_one(text: str, dim: int) -> list[float]:
    vec = [0.0] * dim
    for tok in _tokens(text):
        digest = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
        sign = 1.0 if (digest >> 64) & 1 else -1.0
        vec[digest % dim] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        vec[0] = 1.0
        return vec
    return [v / norm for v in vec]


async def embed_texts(texts: list[str], dim: int) -> list[list[float]]:
    return [embed_one(t, dim) for t in texts]


def _last_user_content(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return str(msg.get("content") or "")
    return ""


def _done_chunk(eval_count: int, prompt_chars: int) -> dict[str, Any]:
    return {
        "done": True,
        "done_reason": "stop",
        "eval_count": eval_count,
        "prompt_eval_count": max(1, prompt_chars // 4),
        "eval_duration": max(1, eval_count) * 10_000_000,  # 100 tok/s
    }


async def stream_chat(
    messages: list[dict[str, Any]],
    think: bool,
    tools: list[dict[str, Any]] | None = None,
) -> AsyncIterator[dict[str, Any]]:
    prompt_chars = sum(len(str(m.get("content") or "")) for m in messages)
    if think:
        yield {"message": {"thinking": "[fake] Thinking about the request."}}

    tool_msgs = [m for m in messages if m.get("role") == "tool"]
    question = _last_user_content(messages)

    if tools and not tool_msgs:
        query = question.strip().splitlines()[-1][:200] if question.strip() else "main"
        yield {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "search_code", "arguments": {"query": query}}}
                ],
            }
        }
        yield _done_chunk(12, prompt_chars)
        return

    if tool_msgs:
        match = _TOOL_FILE_RE.search(str(tool_msgs[-1].get("content") or ""))
        answer = (
            f"[fake] The most relevant code is in [{match.group(1)}:{match.group(2)}-{match.group(3)}]."
            if match
            else "[fake] The tools returned no matching code."
        )
    else:
        match = _SNIPPET_RE.search(question)
        if match:
            answer = f"[fake] See [{match.group(1)}:{match.group(2)}-{match.group(3)}]."
        else:
            tail = question.strip().splitlines()[-1][:200] if question.strip() else ""
            answer = f"[fake] You asked: {tail}"

    words = answer.split(" ")
    for idx, word in enumerate(words):
        yield {"message": {"content": word if idx == 0 else f" {word}"}}
    yield _done_chunk(len(words), prompt_chars)


async def chat_json(messages: list[dict[str, Any]], schema: dict[str, Any] | None = None) -> str:
    prompt = _last_user_content(messages)
    for msg in messages:
        if msg.get("role") == "user" and _SCAN_HEADER_RE.search(str(msg.get("content") or "")):
            prompt = str(msg["content"])
            break

    header = _SCAN_HEADER_RE.search(prompt)
    if header is None:
        return json.dumps({"findings": []})

    rel_path = header.group(1)
    findings: list[dict[str, Any]] = []
    for raw_line in prompt.splitlines():
        numbered = _NUMBERED_LINE_RE.match(raw_line)
        if not numbered:
            continue
        line_no, code = int(numbered.group(1)), numbered.group(2)
        if code.lstrip().startswith("#"):
            continue
        for pattern, severity, explanation, fix in SECURITY_RULES:
            if pattern.search(code):
                findings.append(
                    {
                        "file": rel_path,
                        "line": line_no,
                        "severity": severity,
                        "explanation": explanation,
                        "fix": fix,
                    }
                )
                break
    return json.dumps({"findings": findings})
