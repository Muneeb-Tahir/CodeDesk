import asyncio

import pytest

from app import db, llm, security


@pytest.fixture(autouse=True)
def reset_async_singletons():
    """Ensure cached DB engines, HTTP clients, and Redis pools never leak across tests."""
    yield
    asyncio.run(_cleanup())


async def _cleanup() -> None:
    await security.close_redis()
    await llm.close_client()
    await db.close_db()
