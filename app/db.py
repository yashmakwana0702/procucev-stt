"""Async SQLAlchemy engine/session plumbing."""

from collections.abc import AsyncIterator

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.pool import NullPool

from app.config import get_settings


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


# NullPool: every checkout opens a fresh asyncpg connection bound to whatever event loop
# is running *right now*. A pooled connection, by contrast, is bound to the loop it was
# first created on and breaks if reused from a different one -- which happens in tests,
# where WS sessions run inside TestClient's own background loop/thread while REST calls
# run on pytest-asyncio's session loop.
_engine = create_async_engine(get_settings().database_url, poolclass=NullPool)
_session_factory = async_sessionmaker(_engine, expire_on_commit=False)


async def get_session() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency yielding a transactional async session per request."""
    async with _session_factory() as session:
        yield session
