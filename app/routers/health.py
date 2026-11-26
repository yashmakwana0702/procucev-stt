"""Health check endpoint."""

import httpx
from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db import get_session
from app.schemas import HealthStatus

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthStatus)
async def health(session: AsyncSession = Depends(get_session)) -> HealthStatus:
    """Report whether the database and llama-swap are reachable."""
    db_ok = False
    try:
        await session.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    llama_swap_ok = False
    settings = get_settings()
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.get(f"{settings.llama_swap_url}/v1/models")
            llama_swap_ok = resp.status_code == 200
    except Exception:
        llama_swap_ok = False

    return HealthStatus(db=db_ok, llama_swap=llama_swap_ok)
