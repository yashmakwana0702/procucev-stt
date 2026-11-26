"""Test fixtures: a throwaway Postgres DB migrated with Alembic, plus an ASGI test client.

Requires the `postgres` service from docker-compose.yml to already be running
(`docker compose up -d postgres`). No model weights or external STT/TTS calls
are exercised here -- this is a GPU-free, network-free (besides Postgres) suite.
"""

import os
import subprocess

# Point the app at a dedicated test database BEFORE any `app.*` module is imported,
# since app.db builds its engine from settings at import time.
MAINTENANCE_URL = "postgresql://procucev:procucev@localhost:5432/postgres"
TEST_DB_NAME = "procucev_stt_test"
os.environ["DATABASE_URL"] = f"postgresql+asyncpg://procucev:procucev@localhost:5432/{TEST_DB_NAME}"

import asyncpg  # noqa: E402
import pytest  # noqa: E402
import pytest_asyncio  # noqa: E402
from httpx import ASGITransport, AsyncClient  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(__file__))


async def _recreate_test_database() -> None:
    conn = await asyncpg.connect(MAINTENANCE_URL)
    try:
        await conn.execute(
            f"""
            SELECT pg_terminate_backend(pid) FROM pg_stat_activity
            WHERE datname = '{TEST_DB_NAME}' AND pid <> pg_backend_pid()
            """
        )
        await conn.execute(f'DROP DATABASE IF EXISTS "{TEST_DB_NAME}"')
        await conn.execute(f'CREATE DATABASE "{TEST_DB_NAME}"')
    finally:
        await conn.close()


def _run_migrations() -> None:
    subprocess.run(
        ["alembic", "upgrade", "head"],
        cwd=REPO_ROOT,
        env=os.environ,
        check=True,
        capture_output=True,
        text=True,
    )


@pytest_asyncio.fixture(scope="session", autouse=True)
async def _test_database():
    """Create a throwaway test DB, migrate it, and tear it down after the session."""
    await _recreate_test_database()
    _run_migrations()
    yield
    from app.lifecycle import dispose_engine

    await dispose_engine()
    await _recreate_test_database()  # leaves a clean (empty, migrated-away) DB behind


@pytest_asyncio.fixture(autouse=True)
async def _clean_table():
    """Truncate the transcriptions table between tests for isolation."""
    from app.db import _session_factory

    async with _session_factory() as session:
        from sqlalchemy import text

        await session.execute(text("TRUNCATE TABLE transcriptions"))
        await session.commit()
    yield


@pytest_asyncio.fixture
async def client():
    """An httpx AsyncClient wired directly to the FastAPI app (no network)."""
    from app.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
