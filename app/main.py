"""FastAPI application entrypoint."""

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.lifecycle import dispose_engine
from app.routers import health, transcriptions

logging.basicConfig(level=logging.INFO)

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
STATIC_DIR = os.path.join(PROJECT_ROOT, "app", "static")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Release pooled DB connections on shutdown."""
    yield
    await dispose_engine()


app = FastAPI(title="Procucev STT", lifespan=lifespan)

app.include_router(health.router)
app.include_router(transcriptions.router)

app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
