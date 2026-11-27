"""FastAPI application entrypoint."""

import asyncio
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.lifecycle import dispose_engine
from app.routers import health, transcribe_ws, transcriptions, tts
from app.stt.gpu_lease import GpuLease
from app.stt.sravaani_engine import SraVaaniEngine, load_model
from app.stt.whisper_engine import WhisperEngine
from app.stt.worker import run_on_worker
from app.tts.kokoro_client import KokoroClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
STATIC_DIR = os.path.join(PROJECT_ROOT, "app", "static")

GPU_IDLE_POLL_S = 10


async def _idle_eviction_loop(app: FastAPI) -> None:
    """Periodically offload an idle GPU-resident model back to CPU (plan: GPU_IDLE_TTL_S)."""
    lease: GpuLease = app.state.gpu_lease
    while True:
        await asyncio.sleep(GPU_IDLE_POLL_S)
        evicted = await run_on_worker(lease.evict_if_idle)
        if evicted:
            logger.info("SraVaani idle-evicted from GPU back to CPU")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Eagerly load SraVaani onto CPU RAM at startup (warm start), release on shutdown.

    Tests pre-populate `app.state.stt_engines` (and often `app.state.settings`, to control
    things like `window_interval_ms`) with fakes and never run this lifespan for real, but
    TestClient *can* invoke it as a context manager -- skip the real (slow,
    network-dependent) model load if a test already set engines up, and don't clobber a
    test's own pre-set settings object with the real get_settings() one.
    """
    settings = getattr(app.state, "settings", None) or get_settings()
    app.state.settings = settings
    app.state.active_sessions = 0
    # 30s: whisper-turbo transcription calls observed up to ~15s cold-start on the live
    # llama-swap server (see README's "llama-swap whisper-turbo" section), far past a
    # typical short API timeout.
    app.state.llama_swap_client = httpx.AsyncClient(timeout=30.0)

    eviction_task = None
    if not getattr(app.state, "stt_engines", None):
        model = await run_on_worker(load_model, settings.hf_token, "cpu")
        sravaani_engine = SraVaaniEngine(model, settings.sravaani_lookahead_ms)
        gpu_lease = GpuLease(
            model=model,
            llama_swap_url=settings.llama_swap_url,
            gpu_idle_ttl_s=settings.gpu_idle_ttl_s,
            device_setting=settings.device,
            http_client=app.state.llama_swap_client,
        )
        whisper_engine = WhisperEngine(
            http_client=app.state.llama_swap_client,
            llama_swap_url=settings.llama_swap_url,
            model=settings.whisper_model,
            language=settings.whisper_language,
            gpu_lease=gpu_lease,
        )
        app.state.stt_engines = {"sravaani": sravaani_engine, "whisper": whisper_engine}
        app.state.gpu_lease = gpu_lease
        eviction_task = asyncio.create_task(_idle_eviction_loop(app))

    if not getattr(app.state, "kokoro_client", None):
        app.state.kokoro_client = KokoroClient(
            http_client=app.state.llama_swap_client,
            llama_swap_url=settings.llama_swap_url,
            model=settings.tts_model,
        )

    try:
        yield
    finally:
        if eviction_task is not None:
            eviction_task.cancel()
        await app.state.llama_swap_client.aclose()
        await dispose_engine()


app = FastAPI(title="Procucev STT", lifespan=lifespan)

app.include_router(health.router)
app.include_router(transcriptions.router)
app.include_router(transcribe_ws.router)
app.include_router(tts.router)

app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
