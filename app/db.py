import datetime as dt
import math
import os
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, Integer, String, Text, delete, func, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.rag import CodeChunkData, rerank_code_candidates

EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker | None = None


class Base(DeclarativeBase):
    pass


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[str] = mapped_column(String(36), index=True)
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )


class CodeChunk(Base):
    __tablename__ = "code_chunks"

    id: Mapped[int] = mapped_column(primary_key=True)
    repo: Mapped[str] = mapped_column(String(255), index=True)
    file_path: Mapped[str] = mapped_column(String(512))
    start_line: Mapped[int] = mapped_column(Integer)
    end_line: Mapped[int] = mapped_column(Integer)
    content: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBED_DIM))
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )


class Repository(Base):
    __tablename__ = "repositories"

    name: Mapped[str] = mapped_column(String(255), primary_key=True)
    root_path: Mapped[str] = mapped_column(String(1024))
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
    )


def is_postgres_url(url: str) -> bool:
    return url.strip().lower().startswith("postgresql")


def get_session_factory() -> async_sessionmaker:
    global _engine, _session_factory
    if _session_factory is None:
        url = os.environ["DATABASE_URL"].strip()
        _engine = create_async_engine(url)
        _session_factory = async_sessionmaker(_engine, expire_on_commit=False)
    return _session_factory


async def init_db() -> None:
    get_session_factory()
    assert _engine is not None
    async with _engine.begin() as conn:
        if _engine.dialect.name == "postgresql":
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)
        if _engine.dialect.name == "postgresql":
            # HNSW works accurately even when created on an empty table (unlike IVFFlat).
            await conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_code_chunks_embedding_hnsw "
                    "ON code_chunks USING hnsw (embedding vector_cosine_ops)"
                )
            )


async def close_db() -> None:
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _session_factory = None


async def history(conversation_id: str, limit: int = 12) -> list[dict[str, str]]:
    """Return the most recent messages, oldest first, before token-budget trimming."""
    query = (
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.id.desc())
        .limit(limit)
    )
    session_factory = get_session_factory()
    async with session_factory() as session:
        rows = (await session.scalars(query)).all()
    return [{"role": m.role, "content": m.content} for m in reversed(rows)]


async def save_turn(conversation_id: str, question: str, answer: str) -> None:
    session_factory = get_session_factory()
    async with session_factory() as session, session.begin():
        session.add(Message(conversation_id=conversation_id, role="user", content=question))
        session.add(Message(conversation_id=conversation_id, role="assistant", content=answer))


async def replace_repo_chunks(
    repo: str,
    chunks: list[CodeChunkData],
    embeddings: list[list[float]],
    root_path: str | None = None,
) -> int:
    """Atomically replace all indexed chunks (and registered path) for a repository."""
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings length mismatch")

    session_factory = get_session_factory()
    async with session_factory() as session, session.begin():
        if root_path is not None:
            existing = await session.get(Repository, repo)
            if existing is None:
                session.add(Repository(name=repo, root_path=root_path))
            else:
                existing.root_path = root_path
        await session.execute(delete(CodeChunk).where(CodeChunk.repo == repo))
        session.add_all(
            [
                CodeChunk(
                    repo=repo,
                    file_path=chunk.file_path,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    content=chunk.content,
                    embedding=vec,
                )
                for chunk, vec in zip(chunks, embeddings, strict=True)
            ]
        )
    return len(chunks)


async def get_repo_path(repo: str) -> str | None:
    session_factory = get_session_factory()
    async with session_factory() as session:
        record = await session.get(Repository, repo)
    return record.root_path if record is not None else None


async def repo_chunk_count(repo: str) -> int:
    session_factory = get_session_factory()
    query = select(func.count(CodeChunk.id)).where(CodeChunk.repo == repo)
    async with session_factory() as session:
        count = await session.scalar(query)
    return int(count or 0)


async def list_repos() -> list[dict[str, Any]]:
    session_factory = get_session_factory()
    query = (
        select(CodeChunk.repo, func.count(CodeChunk.id).label("chunks"))
        .group_by(CodeChunk.repo)
        .order_by(CodeChunk.repo.asc())
    )
    async with session_factory() as session:
        rows = (await session.execute(query)).all()
    return [{"repo": row.repo, "chunks": int(row.chunks)} for row in rows]


def build_pgvector_search_query(repo: str, query_embedding: list[float], top_k: int):
    """Build the native PostgreSQL pgvector cosine-distance query (<=> operator)."""
    distance = CodeChunk.embedding.cosine_distance(query_embedding)
    return (
        select(CodeChunk, (1.0 - distance).label("score"))
        .where(CodeChunk.repo == repo)
        .order_by(distance.asc())
        .limit(top_k)
    )


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


async def search_chunks(
    repo: str,
    query_embedding: list[float],
    top_k: int = 5,
    query_text: str = "",
) -> list[dict[str, Any]]:
    """Retrieve pgvector cosine-nearest candidates and rerank with code-symbol signals."""
    session_factory = get_session_factory()
    assert _engine is not None
    candidate_k = max(top_k * 4, 20) if query_text else top_k

    if _engine.dialect.name == "postgresql":
        query = build_pgvector_search_query(repo, query_embedding, candidate_k)
        async with session_factory() as session:
            rows = (await session.execute(query)).all()
        candidates = [
            {
                "file_path": chunk.file_path,
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
                "content": chunk.content,
                "score": round(float(score), 3),
            }
            for chunk, score in rows
        ]
    else:
        # SQLite fallback used only when ALLOW_SQLITE_FOR_TESTS=1 in offline unit tests
        async with session_factory() as session:
            all_rows = (
                await session.scalars(select(CodeChunk).where(CodeChunk.repo == repo))
            ).all()
        scored = sorted(
            (
                (_cosine_similarity(list(row.embedding), query_embedding), row)
                for row in all_rows
            ),
            key=lambda pair: pair[0],
            reverse=True,
        )[:candidate_k]
        candidates = [
            {
                "file_path": row.file_path,
                "start_line": row.start_line,
                "end_line": row.end_line,
                "content": row.content,
                "score": round(float(score), 3),
            }
            for score, row in scored
        ]

    if query_text:
        return rerank_code_candidates(query_text, candidates, top_k=top_k)
    return candidates[:top_k]
