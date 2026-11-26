"""WS /ws/transcribe: live transcription per the contract in docs/PLAN.md.

Client->server: text `{"type":"start","engine":"sravaani"|"whisper","title"?}`, binary
PCM16 LE frames, text `{"type":"stop"}`.
Server->client: `{"type":"status","state":"loading"|"ready","device"}`,
`{"type":"partial","text","revision"}`, `{"type":"final","text","revision","transcription_id"}`,
`{"type":"error","message"}`.

Frames that arrive before the engine/session is ready are buffered and fed once ready, so
the first second of audio is never lost.
"""

import json
import logging
import time
import uuid

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.db import get_session
from app.services import transcription_service
from app.stt.debug_audio import save_session_audio
from app.stt.worker import run_on_worker

logger = logging.getLogger(__name__)

router = APIRouter()


def _pcm16_bytes_to_f32(raw: bytes) -> np.ndarray:
    """Decode little-endian PCM16 mono samples to float32 in [-1, 1]."""
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


class TranscribeConnection:
    """Per-connection state machine driving one WS session end to end."""

    def __init__(self, websocket: WebSocket) -> None:
        self._ws = websocket
        self._app_state = websocket.app.state
        self._revision = 0
        self._session = None
        self._engine_name: str | None = None
        self._title: str | None = None
        self._started_at: float | None = None
        self._buffered_frames: list[bytes] = []
        self._ready = False
        self._debug_chunks: list[np.ndarray] = []

    async def run(self) -> None:
        await self._ws.accept()
        try:
            while True:
                message = await self._ws.receive()
                if message["type"] == "websocket.disconnect":
                    return
                if message.get("text") is not None:
                    done = await self._handle_text(message["text"])
                    if done:
                        return
                elif message.get("bytes") is not None:
                    await self._handle_frame(message["bytes"])
        except WebSocketDisconnect:
            return
        finally:
            self._release_gpu_lease()

    async def _handle_text(self, raw: str) -> bool:
        """Handle one text control message. Returns True if the session is now done."""
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            await self._send_error("invalid JSON")
            return False

        msg_type = data.get("type")
        if msg_type == "start":
            await self._handle_start(data)
            return False
        if msg_type == "stop":
            await self._handle_stop()
            return True
        await self._send_error(f"unknown message type: {msg_type}")
        return False

    async def _handle_start(self, data: dict) -> None:
        engines: dict = self._app_state.stt_engines
        engine_name = data.get("engine") or self._app_state.settings.stt_default_engine
        if engine_name not in engines:
            await self._send_error(f"unknown engine: {engine_name}")
            return

        self._engine_name = engine_name
        self._title = data.get("title") or "Untitled"
        self._started_at = time.monotonic()
        engine = engines[engine_name]

        await self._ws.send_json({"type": "status", "state": "loading", "device": None})

        device = None
        lease = getattr(self._app_state, "gpu_lease", None) if engine_name == "sravaani" else None
        if lease is not None:
            device = await lease.acquire()

        self._session = await run_on_worker(engine.open_session)
        self._ready = True
        await self._ws.send_json({"type": "status", "state": "ready", "device": device})

        for frame in self._buffered_frames:
            await self._feed(frame)
        self._buffered_frames.clear()

    async def _handle_frame(self, raw: bytes) -> None:
        if not self._ready or self._session is None:
            self._buffered_frames.append(raw)
            return
        await self._feed(raw)

    async def _feed(self, raw: bytes) -> None:
        pcm = _pcm16_bytes_to_f32(raw)
        if self._app_state.settings.debug_save_audio:
            self._debug_chunks.append(pcm)
        text = await run_on_worker(self._session.feed, pcm)
        if text is not None:
            self._revision += 1
            await self._ws.send_json({"type": "partial", "text": text, "revision": self._revision})

    async def _handle_stop(self) -> None:
        if self._session is None:
            await self._send_error("stop received before start")
            return

        text = await run_on_worker(self._session.finalize)
        duration_ms = (
            int((time.monotonic() - self._started_at) * 1000) if self._started_at else None
        )

        if self._app_state.settings.debug_save_audio and self._debug_chunks:
            debug_path = save_session_audio(self._debug_chunks, self._engine_name or "unknown")
            logger.info("debug audio saved: %s", debug_path)

        async for db in get_session():
            row = await transcription_service.create_from_engine(
                db,
                title=self._title or "Untitled",
                text=text or "",
                engine=self._engine_name or "sravaani",
                duration_ms=duration_ms,
            )
            transcription_id = row.id
            break

        self._revision += 1
        self._release_gpu_lease()
        await self._ws.send_json(
            {
                "type": "final",
                "text": text,
                "revision": self._revision,
                "transcription_id": str(transcription_id),
            }
        )

    def _release_gpu_lease(self) -> None:
        lease = getattr(self._app_state, "gpu_lease", None)
        if lease is not None and self._engine_name == "sravaani":
            lease.release()

    async def _send_error(self, message: str) -> None:
        await self._ws.send_json({"type": "error", "message": message})


@router.websocket("/ws/transcribe")
async def transcribe_ws(websocket: WebSocket) -> None:
    """Entry point: delegate to TranscribeConnection for the full session lifecycle."""
    await TranscribeConnection(websocket).run()
