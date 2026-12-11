"""Background Redis security scan worker: python -m app.worker"""

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any

from app import llm, rag, security


def _configure_worker_logger() -> logging.Logger:
    logger = logging.getLogger("codedesk")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
        )
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


log = _configure_worker_logger()


async def execute_queued_payload(redis_client: Any, raw_payload: str) -> None:
    """Process one dequeued JSON job payload and persist final status in Redis."""
    data = json.loads(raw_payload)
    job_id = str(data["job_id"])
    repo = str(data["repo"])
    repo_root_raw = str(data["repo_root"])
    include_tests = bool(data.get("include_tests", False))

    job = await security.get_scan_job(redis_client, job_id)
    if job is None:
        log.warning("worker.missing_job job_id=%s", job_id)
        return

    job.status = "running"
    job.started_at = security._utc_now_iso()
    await security.save_scan_job(redis_client, job)
    log.info("worker.job_start job_id=%s repo=%s", job_id, repo)

    async def report_progress(scanned: int, total: int, retries: int) -> None:
        job.files_scanned = scanned
        job.files_total = total
        job.retries_used = retries
        await security.save_scan_job(redis_client, job)

    try:
        _, validated_root = rag.validate_repo_path(repo_root_raw)
        findings, total_files, retries_used = await security.scan_repository(
            Path(validated_root),
            include_tests=include_tests,
            on_progress=report_progress,
        )
        job.status = "completed"
        job.files_total = total_files
        job.files_scanned = total_files
        job.retries_used = retries_used
        job.findings = findings
        job.finished_at = security._utc_now_iso()
        await security.save_scan_job(redis_client, job)
        log.info(
            "worker.job_done job_id=%s repo=%s files=%d findings=%d retries=%d",
            job_id,
            repo,
            total_files,
            len(findings),
            retries_used,
        )
    except (ValueError, llm.LLMError, security.ScanValidationError) as exc:
        job.status = "failed"
        job.error = str(exc)
        job.finished_at = security._utc_now_iso()
        await security.save_scan_job(redis_client, job)
        log.warning("worker.job_failed job_id=%s detail=%s", job_id, exc)
    except Exception:
        job.status = "failed"
        job.error = "Unexpected worker error, see worker log"
        job.finished_at = security._utc_now_iso()
        await security.save_scan_job(redis_client, job)
        log.exception("worker.unexpected_error job_id=%s", job_id)


async def process_one_job(redis_client: Any, timeout_seconds: int = 1) -> bool:
    """Pop at most one job from Redis and run it. Returns True if a job was processed."""
    item = await redis_client.blpop(security.QUEUE_KEY, timeout=timeout_seconds)
    if not item:
        return False
    _, raw_payload = item
    await execute_queued_payload(redis_client, raw_payload)
    return True


async def run_worker_forever() -> None:
    if not os.getenv("MODEL", "").strip():
        raise RuntimeError("Set the MODEL environment variable before starting app.worker")

    llm.parse_num_ctx()
    llm.init_client()
    redis_client = security.get_redis()
    await redis_client.ping()
    log.info(
        "CodeDesk security worker listening on queue=%s (model=%s)",
        security.QUEUE_KEY,
        os.environ["MODEL"].strip(),
    )

    try:
        while True:
            await process_one_job(redis_client, timeout_seconds=2)
    finally:
        await llm.close_client()
        await security.close_redis()


def main() -> None:
    try:
        asyncio.run(run_worker_forever())
    except KeyboardInterrupt:
        log.info("CodeDesk security worker stopped.")


if __name__ == "__main__":
    main()
