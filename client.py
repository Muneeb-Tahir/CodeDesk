"""Terminal client for CodeDesk Stage 4 (Chat, RAG, Agent, and Queued Security Scans).

Commands inside the prompt:
  /index <path>     Index a local repository folder and enable agent + security scans
  /repos            List all indexed repositories and chunk counts
  /repo <name|off>  Switch active repository (or disable repo context)
  /scan [repo]      Enqueue a Redis security scan job and poll until it finishes
  /job <job_id>     Check the status/findings of a queued security scan job
  /agent <on|off>   Toggle Stage 3 tool-calling agent vs Stage 2 single-shot RAG
  /steps <1-10>     Set maximum agent tool-calling steps (default 6)
  /fast             Switch to fast mode (no thinking trace)
  /deep             Switch to deep thinking mode (streams reasoning tokens)
  /new              Start a fresh conversation
  /quit             Exit the client
"""

import json
import os
import sys
import time
from typing import Any

import httpx

DIM = "\033[90m"
CYAN = "\033[36m"
YELLOW = "\033[33m"
GREEN = "\033[32m"
RED = "\033[31m"
RESET = "\033[0m"


def _print_scan_report(job: dict[str, Any]) -> None:
    status = job.get("status")
    files_scanned = job.get("files_scanned", 0)
    files_total = job.get("files_total", 0)
    retries = job.get("retries_used", 0)

    if status == "failed":
        print(f"{RED}[scan failed]{RESET} {job.get('error')}", file=sys.stderr)
        return

    findings = job.get("findings", [])
    print(
        f"{GREEN}[scan {status}]{RESET} repo={job.get('repo')} | "
        f"files={files_scanned}/{files_total} | findings={len(findings)} | retries={retries}"
    )
    if not findings:
        print("  No security issues reported.")
        return

    for idx, item in enumerate(findings, start=1):
        sev = str(item.get("severity", "")).upper()
        sev_color = RED if sev in ("CRITICAL", "HIGH") else YELLOW
        print(
            f"\n  {idx}. {sev_color}[{sev}]{RESET} {item['file']}:{item['line']}\n"
            f"     Why: {item['explanation']}\n"
            f"     Fix: {item['fix']}"
        )


def _poll_scan_job(base_url: str, headers: dict[str, str], job_id: str) -> None:
    print(f"Polling job {job_id} (press Ctrl+C to stop watching; worker continues in background)...")
    last_progress = ""
    try:
        while True:
            resp = httpx.get(f"{base_url}/scan/{job_id}", headers=headers, timeout=30.0)
            if resp.status_code != 200:
                print(f"HTTP {resp.status_code}: {resp.text}", file=sys.stderr)
                return
            job = resp.json()
            status = job.get("status")
            progress = (
                f"  status={status} ({job.get('files_scanned', 0)}/"
                f"{job.get('files_total', 0)} files, retries={job.get('retries_used', 0)})"
            )
            if progress != last_progress:
                print(f"{DIM}{progress}{RESET}")
                last_progress = progress
            if status in ("completed", "failed"):
                _print_scan_report(job)
                return
            time.sleep(1.5)
    except KeyboardInterrupt:
        print(f"\nStopped watching. Check later with: /job {job_id}")


def main() -> int:
    api_key = os.getenv("API_KEY", "").strip()
    if not api_key:
        print("Error: Set $env:API_KEY before running client.py", file=sys.stderr)
        return 1

    base_url = os.getenv("CODEDESK_URL", "http://127.0.0.1:8000").rstrip("/")
    headers = {"X-API-Key": api_key}
    conversation_id: str | None = None
    mode = "fast"
    active_repo: str | None = os.getenv("REPO", "").strip() or None
    agent_enabled = True
    max_steps = 6

    print(f"CodeDesk client connected to {base_url}")
    print(
        "Commands: /index <path>, /repos, /repo <name|off>, /scan [repo], /job <id>, "
        "/agent <on|off>, /steps <1-10>, /fast, /deep, /new, /quit"
    )

    while True:
        repo_label = active_repo or "off"
        agent_label = f"agent:{'on' if (agent_enabled and active_repo) else 'off'}"
        try:
            text = input(f"\n[{mode} | repo:{repo_label} | {agent_label}] you> ")
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.")
            return 0

        command = text.strip()
        if not command:
            continue
        if command in ("/quit", "/exit"):
            print("Goodbye.")
            return 0
        if command in ("/fast", "/deep"):
            mode = command[1:]
            print(f"Switched mode to '{mode}'.")
            continue
        if command == "/new":
            conversation_id = None
            print("Started a new conversation.")
            continue
        if command.startswith("/agent"):
            arg = command[len("/agent") :].strip().lower()
            if arg in ("on", "true", "1"):
                agent_enabled = True
                print("Agent tool-calling enabled (active whenever a repo is selected).")
            elif arg in ("off", "false", "0"):
                agent_enabled = False
                print("Agent disabled (using single-shot Stage 2 RAG when a repo is selected).")
            else:
                print(f"Agent is {'on' if agent_enabled else 'off'}. Usage: /agent on | /agent off")
            continue
        if command.startswith("/steps"):
            arg = command[len("/steps") :].strip()
            try:
                val = int(arg)
                if not 1 <= val <= 10:
                    raise ValueError
                max_steps = val
                print(f"Agent max_steps set to {max_steps}.")
            except ValueError:
                print(f"Current max_steps={max_steps}. Usage: /steps <1-10>")
            continue
        if command == "/repos":
            try:
                resp = httpx.get(f"{base_url}/repos", headers=headers, timeout=30.0)
                if resp.status_code != 200:
                    print(f"HTTP {resp.status_code}: {resp.text}", file=sys.stderr)
                    continue
                repos = resp.json().get("repos", [])
                if not repos:
                    print("No repositories indexed yet. Run: /index .")
                else:
                    for item in repos:
                        print(f"  - {item['repo']} ({item['chunks']} chunks)")
            except httpx.HTTPError as exc:
                print(f"HTTP error: {exc}", file=sys.stderr)
            continue

        if command.startswith("/index"):
            raw_path = command[len("/index") :].strip()
            if not raw_path:
                print("Usage: /index <path-to-repo>   (example: /index .)")
                continue
            print(f"Indexing '{raw_path}' with local embeddings...")
            try:
                resp = httpx.post(
                    f"{base_url}/index",
                    json={"repo_path": raw_path},
                    headers=headers,
                    timeout=600.0,
                )
                if resp.status_code != 200:
                    print(f"HTTP {resp.status_code}: {resp.text}", file=sys.stderr)
                    continue
                info = resp.json()
                active_repo = info["repo"]
                print(
                    f"Indexed repo '{active_repo}': {info['files_indexed']} files, "
                    f"{info['chunks_indexed']} chunks in {info['elapsed_seconds']}s."
                )
            except httpx.HTTPError as exc:
                print(f"HTTP error: {exc}", file=sys.stderr)
            continue

        if command.startswith("/repo"):
            target = command[len("/repo") :].strip()
            if not target:
                print(f"Active repo: {active_repo or 'off'} (Usage: /repo <name> or /repo off)")
            elif target.lower() in ("off", "none"):
                active_repo = None
                print("Disabled repository context (plain chat mode).")
            else:
                active_repo = target
                print(f"Active repo set to '{active_repo}'.")
            continue

        if command.startswith("/scan"):
            target_repo = command[len("/scan") :].strip() or active_repo
            if not target_repo:
                print("Select or index a repository first (e.g. '/index .'), or run '/scan <repo>'.")
                continue
            try:
                resp = httpx.post(
                    f"{base_url}/scan",
                    json={"repo": target_repo},
                    headers=headers,
                    timeout=30.0,
                )
                if resp.status_code != 202:
                    print(f"HTTP {resp.status_code}: {resp.text}", file=sys.stderr)
                    continue
                job = resp.json()
                print(f"Enqueued security scan job {job['job_id']} for repo '{target_repo}'.")
                _poll_scan_job(base_url, headers, job["job_id"])
            except httpx.HTTPError as exc:
                print(f"HTTP error: {exc}", file=sys.stderr)
            continue

        if command.startswith("/job"):
            job_id = command[len("/job") :].strip()
            if not job_id:
                print("Usage: /job <job_id>")
                continue
            try:
                resp = httpx.get(f"{base_url}/scan/{job_id}", headers=headers, timeout=30.0)
                if resp.status_code != 200:
                    print(f"HTTP {resp.status_code}: {resp.text}", file=sys.stderr)
                    continue
                _print_scan_report(resp.json())
            except httpx.HTTPError as exc:
                print(f"HTTP error: {exc}", file=sys.stderr)
            continue

        use_agent = bool(active_repo and agent_enabled)
        body = {
            "message": text,
            "mode": mode,
            "conversation_id": conversation_id,
            "repo": active_repo,
            "agent": use_agent,
            "max_steps": max_steps,
        }

        try:
            with httpx.stream(
                "POST", f"{base_url}/chat", json=body, headers=headers, timeout=300.0
            ) as response:
                if response.status_code != 200:
                    error_body = response.read().decode("utf-8", errors="replace")
                    print(f"HTTP {response.status_code}: {error_body}", file=sys.stderr)
                    continue

                event: str | None = None
                in_thinking = False
                for line in response.iter_lines():
                    if line.startswith("event: "):
                        event = line[7:]
                    elif line.startswith("data: "):
                        data = json.loads(line[6:])
                        if event == "start":
                            conversation_id = data["conversation_id"]
                        elif event == "sources":
                            refs = [
                                f"{s['file_path']}:{s['start_line']}-{s['end_line']} ({s['score']})"
                                for s in data.get("sources", [])
                            ]
                            if refs:
                                print(f"{CYAN}[sources] {', '.join(refs)}{RESET}")
                        elif event == "tool_call":
                            if in_thinking:
                                print(RESET)
                                in_thinking = False
                            step = data.get("step")
                            limit = data.get("max_steps")
                            tool = data.get("tool")
                            args = json.dumps(data.get("arguments", {}))
                            print(f"{YELLOW}[tool {step}/{limit}] {tool}({args}){RESET}", flush=True)
                        elif event == "tool_result":
                            color = GREEN if data.get("ok") else RED
                            summary = data.get("summary", "")
                            sec = data.get("elapsed_seconds", 0)
                            print(f"{color}  -> {summary} ({sec}s){RESET}", flush=True)
                        elif event == "thinking":
                            if not in_thinking:
                                print(f"{DIM}[thinking] ", end="", flush=True)
                                in_thinking = True
                            print(data["text"], end="", flush=True)
                        elif event == "token":
                            if in_thinking:
                                print(f"{RESET}\n\n", end="", flush=True)
                                in_thinking = False
                            print(data["text"], end="", flush=True)
                        elif event == "error":
                            if in_thinking:
                                print(RESET)
                                in_thinking = False
                            print(f"\n[error] {data.get('detail')}", file=sys.stderr)
                        elif event == "done":
                            if in_thinking:
                                print(RESET)
                                in_thinking = False
                            ttft = data.get("first_token_seconds")
                            tps = data.get("tokens_per_second")
                            tokens = data.get("eval_count")
                            prompt_tokens = data.get("prompt_eval_count")
                            if "tool_calls" in data:
                                extra = (
                                    f"steps={data.get('steps_used')} | "
                                    f"tools={data.get('tool_calls')}"
                                )
                            else:
                                extra = f"sources={data.get('sources_used', 0)}"
                            print(
                                f"\n{DIM}(ttft={ttft}s | {tps} tok/s | out={tokens} tok | "
                                f"in={prompt_tokens} tok | {extra}){RESET}"
                            )
        except KeyboardInterrupt:
            print(f"{RESET}\n[cancelled stream]")
        except httpx.ConnectError:
            print(
                f"Cannot connect to {base_url}. Is 'python -m uvicorn app.main:app' running?",
                file=sys.stderr,
            )
        except httpx.HTTPError as exc:
            print(f"HTTP error: {exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
