"""Helpers for disposing shared resources (used on app shutdown and in tests)."""

from app.db import _engine


async def dispose_engine() -> None:
    """Close all pooled DB connections."""
    await _engine.dispose()
