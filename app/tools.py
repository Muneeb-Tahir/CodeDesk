import asyncio
from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
from typing import Any
import uuid

from app import db, llm, rag

DEFAULT_SANDBOX_IMAGE = "codedesk-sandbox:latest"
MAX_READ_LINES = 150
MAX_TOOL_OUTPUT_CHARS = 4500


class ToolError(Exception):
    """Safe, expected tool validation or sandbox execution error."""


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    output: str
    summary: str


TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": (
                "Semantic + identifier search across the indexed repository. Returns the top "
                "matching code snippets with exact file paths and 1-based line numbers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Question, symbol name, or concept to search for.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of chunks to return (1 to 8, default 5).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read exact line-numbered source text from a relative file path inside the "
                "chosen repository (up to 150 lines per call)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative file path inside the repository, e.g. 'app/main.py'.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "1-based starting line number (default 1).",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "1-based inclusive ending line number (default start_line + 80).",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": (
                "Run pytest inside an isolated, network-disabled, resource-limited Docker "
                "container with a non-root user and read-only repository mount."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": (
                            "Optional relative test file or directory inside the repository "
                            "(e.g. 'tests/test_chat.py'). Leave empty to run the full test suite."
                        ),
                    }
                },
            },
        },
    },
]


def resolve_safe_repo_path(
    repo_root: Path,
    relative_path: str,
    *,
    must_exist: bool = True,
    allow_dir: bool = False,
    forbid_secrets: bool = True,
) -> Path:
    """Resolve relative_path strictly inside repo_root, blocking traversal, symlinks, and secrets."""
    if "\x00" in relative_path:
        raise ToolError("Path must not contain null bytes")

    cleaned = relative_path.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]

    if not cleaned or cleaned == ".":
        if allow_dir:
            return repo_root.resolve()
        raise ToolError("File path must not be empty")

    if cleaned.startswith("/") or ":" in cleaned:
        raise ToolError("Absolute paths and drive letters are not allowed; use a repo-relative path")

    parts = PurePosixPath(cleaned).parts
    if any(part in ("..", "") for part in parts):
        raise ToolError("Parent-directory traversal ('..') is not allowed")

    root_resolved = repo_root.resolve()
    current = root_resolved
    for part in parts:
        if part in rag.IGNORED_DIRS and part in (".git", ".venv", "venv"):
            raise ToolError(f"Access to '{part}' directory is restricted")
        current = current / part
        if current.is_symlink():
            raise ToolError("Symlinks inside the repository are not allowed")

    resolved = current.resolve(strict=False)
    if not resolved.is_relative_to(root_resolved):
        raise ToolError("Resolved path escapes the repository boundary")

    if must_exist and not resolved.exists():
        raise ToolError(f"Path '{cleaned}' does not exist in the repository")

    if resolved.exists():
        if resolved.is_dir() and not allow_dir:
            raise ToolError(f"'{cleaned}' is a directory, not a file")
        if forbid_secrets and resolved.is_file():
            lower_name = resolved.name.lower()
            if (
                lower_name in rag.SECRET_FILENAMES
                or lower_name.startswith(".env.")
                or resolved.suffix.lower() in rag.SECRET_EXTENSIONS
            ):
                raise ToolError(f"Reading sensitive file '{cleaned}' is blocked by policy")

    return resolved


def find_docker_binary() -> str:
    """Locate docker CLI even if the current Windows terminal has a stale PATH."""
    found = shutil.which("docker")
    if found:
        return found

    candidates = [
        Path(os.getenv("LOCALAPPDATA", "")) / "Programs/DockerDesktop/resources/bin/docker.exe",
        Path(os.getenv("LOCALAPPDATA", "")) / "Programs/Docker/Docker/resources/bin/docker.exe",
        Path("C:/Program Files/Docker/Docker/resources/bin/docker.exe"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise ToolError("Docker CLI ('docker') was not found. Ensure Docker Desktop is installed.")


async def tool_search_code(repo_name: str, args: dict[str, Any]) -> ToolResult:
    query = str(args.get("query") or "").strip()
    if not query:
        raise ToolError("search_code requires a non-empty 'query'")
    raw_k = args.get("top_k", 5)
    try:
        top_k = max(1, min(8, int(raw_k)))
    except (TypeError, ValueError) as exc:
        raise ToolError("top_k must be an integer between 1 and 8") from exc

    query_vec = (await llm.embed_texts([query], kind="query"))[0]
    hits = await db.search_chunks(repo_name, query_vec, top_k=top_k, query_text=query)
    if not hits:
        return ToolResult(ok=True, output="No matching code chunks found.", summary="0 matches")

    blocks: list[str] = []
    for hit in hits:
        numbered = rag.number_lines(hit["content"], int(hit["start_line"]))
        blocks.append(
            f"File: {hit['file_path']} (lines {hit['start_line']}-{hit['end_line']}, score={hit['score']})\n"
            f"{numbered}"
        )
    joined = "\n\n---\n\n".join(blocks)
    top_refs = ", ".join(
        f"{h['file_path']}:{h['start_line']}-{h['end_line']}" for h in hits[:3]
    )
    return ToolResult(ok=True, output=joined, summary=f"{len(hits)} chunks ({top_refs})")


async def tool_read_file(repo_root: Path, args: dict[str, Any]) -> ToolResult:
    raw_path = str(args.get("path") or "")
    target = resolve_safe_repo_path(repo_root, raw_path, must_exist=True, allow_dir=False)

    try:
        start_line = max(1, int(args.get("start_line") or 1))
    except (TypeError, ValueError) as exc:
        raise ToolError("start_line must be a positive integer") from exc

    default_end = start_line + 79
    try:
        end_line = int(args.get("end_line") or default_end)
    except (TypeError, ValueError) as exc:
        raise ToolError("end_line must be a positive integer") from exc

    if end_line < start_line:
        raise ToolError("end_line must be >= start_line")
    if end_line - start_line + 1 > MAX_READ_LINES:
        end_line = start_line + MAX_READ_LINES - 1

    try:
        size = target.stat().st_size
    except OSError as exc:
        raise ToolError(f"Could not stat file: {exc}") from exc
    if size > rag.MAX_FILE_BYTES:
        raise ToolError(f"File exceeds {rag.MAX_FILE_BYTES // 1024} KB read limit")

    raw_bytes = target.read_bytes()
    if b"\x00" in raw_bytes:
        raise ToolError("Binary files cannot be read by read_file")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ToolError("File is not valid UTF-8 text") from exc

    all_lines = text.splitlines()
    total_lines = len(all_lines)
    if total_lines == 0:
        rel_posix = target.relative_to(repo_root.resolve()).as_posix()
        return ToolResult(ok=True, output=f"File: {rel_posix} (empty file)", summary=f"{rel_posix} (empty)")

    if start_line > total_lines:
        raise ToolError(f"start_line={start_line} exceeds total lines ({total_lines})")

    actual_end = min(end_line, total_lines)
    slice_text = "\n".join(all_lines[start_line - 1 : actual_end])
    numbered = rag.number_lines(slice_text, start_line)
    rel_posix = target.relative_to(repo_root.resolve()).as_posix()
    header = f"File: {rel_posix} (lines {start_line}-{actual_end} of {total_lines})\n"
    return ToolResult(
        ok=True,
        output=header + numbered,
        summary=f"{rel_posix}:{start_line}-{actual_end}",
    )


def _normalize_daemon_host_path(raw_host_path: str, *, in_linux_container: bool) -> str:
    """Translate Windows drive paths (D:\\foo) for a Linux container talking to Docker Desktop."""
    cleaned = raw_host_path.strip()
    if (
        in_linux_container
        and len(cleaned) >= 3
        and cleaned[0].isalpha()
        and cleaned[1] == ":"
        and cleaned[2] in ("/", "\\")
    ):
        drive = cleaned[0].lower()
        rest = cleaned[3:].replace("\\", "/").strip("/")
        return f"/run/desktop/mnt/host/{drive}/{rest}" if rest else f"/run/desktop/mnt/host/{drive}"
    return cleaned.replace("\\", "/") if in_linux_container else cleaned


def sandbox_mount_source(repo_root: Path) -> str:
    """Return the repo path as seen by the Docker daemon.

    When the API itself runs in a container (Docker Compose), repos live under
    ALLOWED_REPO_ROOT (e.g. /repos) inside the container, but `docker run -v` is
    resolved by the daemon on the host, so we translate to SANDBOX_HOST_REPOS_DIR.
    """
    resolved = repo_root.resolve()
    host_base = os.getenv("SANDBOX_HOST_REPOS_DIR", "").strip()
    container_base = os.getenv("ALLOWED_REPO_ROOT", "").strip()
    if host_base and container_base:
        base = Path(container_base).resolve()
        if resolved.is_relative_to(base):
            norm_base = _normalize_daemon_host_path(
                host_base, in_linux_container=(os.name != "nt")
            )
            rel = resolved.relative_to(base).as_posix()
            suffix = "" if rel in ("", ".") else f"/{rel}"
            return norm_base.rstrip("/") + suffix
    return str(resolved)


def build_docker_test_command(
    docker_bin: str,
    repo_root: Path,
    rel_target: str | None,
    container_name: str,
    image: str,
    cpus: str = "1.0",
    memory: str = "512m",
) -> list[str]:
    """Construct the hardened, networkless, non-root Docker command for pytest."""
    mount_src = sandbox_mount_source(repo_root)
    cmd = [
        docker_bin,
        "run",
        "--rm",
        "--name",
        container_name,
        "--network",
        "none",
        "--cpus",
        cpus,
        "--memory",
        memory,
        "--memory-swap",
        memory,
        "--pids-limit",
        "64",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=64m",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--user",
        "10001:10001",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "TMPDIR=/tmp",
        "-e",
        "HOME=/tmp",
        "-v",
        f"{mount_src}:/workspace:ro",
        "-w",
        "/workspace",
        image,
        "python",
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
    ]
    if rel_target:
        cmd.extend(["--", rel_target])
    return cmd


def _run_subprocess_sync(cmd: list[str], timeout_seconds: float) -> tuple[int, str, str]:
    """Run a subprocess synchronously (executed in a worker thread for Windows event-loop safety)."""
    completed = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_seconds,
        check=False,
    )
    return completed.returncode, completed.stdout, completed.stderr


async def tool_run_tests(repo_root: Path, args: dict[str, Any]) -> ToolResult:
    raw_target = str(args.get("target") or "").strip()
    rel_target: str | None = None
    if raw_target:
        if raw_target.startswith("-"):
            raise ToolError("Test target must be a relative path, not a CLI flag")
        resolved_target = resolve_safe_repo_path(
            repo_root, raw_target, must_exist=True, allow_dir=True, forbid_secrets=True
        )
        if resolved_target != repo_root.resolve():
            rel_target = resolved_target.relative_to(repo_root.resolve()).as_posix()

    docker_bin = find_docker_binary()
    image = os.getenv("SANDBOX_IMAGE", DEFAULT_SANDBOX_IMAGE).strip()
    timeout_sec = float(os.getenv("SANDBOX_TIMEOUT_SECONDS", "30"))
    cpus = os.getenv("SANDBOX_CPUS", "1.0").strip()
    memory = os.getenv("SANDBOX_MEMORY", "512m").strip()
    container_name = f"codedesk-test-{uuid.uuid4().hex[:10]}"

    cmd = build_docker_test_command(
        docker_bin=docker_bin,
        repo_root=repo_root,
        rel_target=rel_target,
        container_name=container_name,
        image=image,
        cpus=cpus,
        memory=memory,
    )

    try:
        returncode, stdout, stderr = await asyncio.to_thread(
            _run_subprocess_sync, cmd, timeout_sec
        )
    except subprocess.TimeoutExpired:
        # Kill the container inside the Docker daemon too so timed-out tests never linger.
        await asyncio.to_thread(
            _run_subprocess_sync, [docker_bin, "rm", "-f", container_name], 10.0
        )
        raise ToolError(
            f"Test run exceeded {timeout_sec:.0f}s timeout and container was terminated."
        ) from None
    except asyncio.CancelledError:
        await asyncio.to_thread(
            _run_subprocess_sync, [docker_bin, "rm", "-f", container_name], 10.0
        )
        raise

    combined = (stdout + ("\n" + stderr if stderr.strip() else "")).strip()
    if returncode == 125 or "Unable to find image" in stderr or "No such image" in stderr:
        raise ToolError(
            f"Docker sandbox evaluation failed (exit {returncode}): {stderr.strip()}. "
            f"Ensure Docker Desktop is running and '{image}' is built "
            f"('docker build -f Dockerfile.sandbox -t {image} .')."
        )

    if len(combined) > MAX_TOOL_OUTPUT_CHARS:
        half = MAX_TOOL_OUTPUT_CHARS // 2
        combined = (
            combined[:half]
            + "\n... [test output truncated] ...\n"
            + combined[-half:]
        )

    passed = returncode == 0
    status_label = "PASSED" if passed else f"FAILED (exit {returncode})"
    last_line = combined.splitlines()[-1] if combined else status_label
    return ToolResult(
        ok=passed,
        output=f"pytest status: {status_label}\n{combined}",
        summary=f"{status_label} — {last_line[:90]}",
    )


def wrap_untrusted_tool_output(tool_name: str, content: str) -> str:
    """Wrap tool observations in an escaped XML envelope so repo files/test logs stay untrusted."""
    safe = rag._escape_delimiter_tags(content)
    if len(safe) > MAX_TOOL_OUTPUT_CHARS:
        safe = safe[:MAX_TOOL_OUTPUT_CHARS] + "\n... [tool output truncated]"
    return f'<untrusted_tool_output tool="{tool_name}">\n{safe}\n</untrusted_tool_output>'


async def execute_tool(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    repo_name: str,
    repo_root: Path,
) -> ToolResult:
    try:
        if tool_name == "search_code":
            return await tool_search_code(repo_name, arguments)
        if tool_name == "read_file":
            return await tool_read_file(repo_root, arguments)
        if tool_name == "run_tests":
            return await tool_run_tests(repo_root, arguments)
        return ToolResult(
            ok=False,
            output=f"Unknown tool '{tool_name}'. Available tools: search_code, read_file, run_tests.",
            summary=f"unknown tool '{tool_name}'",
        )
    except ToolError as exc:
        return ToolResult(ok=False, output=f"Tool error: {exc}", summary=f"error: {exc}")
    except llm.LLMError as exc:
        return ToolResult(ok=False, output=f"LLM/embedding error: {exc}", summary=f"error: {exc}")
