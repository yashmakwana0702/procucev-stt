"""WS /ws/transcribe: live transcription per the contract in docs/PLAN.md.

Client->server: text `{"type":"start","engine":"sravaani"|"whisper","title"?,"sampleRate"?}`,
binary PCM16 LE frames, text `{"type":"stop"}`.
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
from app.stt.whisper_engine import LlamaSwapError
from app.stt.worker import run_on_worker

logger = logging.getLogger(__name__)

router = APIRouter()

# Rate guard (P2.1 carry-over): catches a capture pipeline whose reported sample rate
# doesn't match what it's actually sending (the P2.1 bug: audio arriving at 3x the claimed
# rate). Checked only once >= this much wall-clock time has passed, since a short burst at
# session start is noisy.
RATE_GUARD_MIN_WALL_S = 3.0
RATE_GUARD_RATIO_LOW = 0.8
RATE_GUARD_RATIO_HIGH = 1.2


def _pcm16_bytes_to_f32(raw: bytes) -> np.ndarray:
    """Decode little-endian PCM16 mono samples to float32 in [-1, 1]."""
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


class TranscribeConnection:
    """Per-connection state machine driving one WS session end to end."""

    def __init__(self, websocket: WebSocket) -> None:
        self._ws = websocket
        self._app_state = websocket.app.state
        # Overridable via app.state.ws_clock in tests, so the rate guard's 3s wall-clock
        # threshold doesn't force a real 3s sleep in the test suite.
        self._clock = getattr(self._app_state, "ws_clock", None) or time.monotonic
        self._revision = 0
        self._session = None
        self._engine_name: str | None = None
        self._title: str | None = None
        self._started_at: float | None = None
        self._buffered_frames: list[bytes] = []
        self._ready = False
        self._ready_sent = False
        self._debug_chunks: list[np.ndarray] = []
        self._audio_seconds_fed = 0.0
        self._terminated = False

    async def run(self) -> None:
        await self._ws.accept()
        try:
            while True:
                message = await self._ws.receive()
                if message["type"] == "websocket.disconnect":
                    return
                if message.get("text") is not None:
                    done = await self._handle_text(message["text"])
                    if done or self._terminated:
                        return
                elif message.get("bytes") is not None:
                    await self._handle_frame(message["bytes"])
                    if self._terminated:
                        return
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

        client_sample_rate = data.get("sampleRate")
        if client_sample_rate is not None:
            logger.info("client reports AudioContext.sampleRate=%s", client_sample_rate)

        self._engine_name = engine_name
        self._title = data.get("title") or "Untitled"
        self._started_at = self._clock()
        engine = engines[engine_name]

        await self._ws.send_json({"type": "status", "state": "loading", "device": None})

        device = None
        lease = getattr(self._app_state, "gpu_lease", None) if engine_name == "sravaani" else None
        if lease is not None:
            device = await lease.acquire()

        self._session = (
            await run_on_worker(engine.open_session)
            if engine_name == "sravaani"
            else engine.open_session()
        )
        self._ready = True  # accept/feed frames now regardless of the client-visible status

        if engine_name == "whisper":
            # "ready" is held back until the first llama-swap call actually succeeds (cold
            # start observed ~15s live) -- see _feed()'s has_decoded check.
            self._ready_sent = False
        else:
            await self._ws.send_json({"type": "status", "state": "ready", "device": device})
            self._ready_sent = True

        for frame in self._buffered_frames:
            await self._feed(frame)
            if self._terminated:
                break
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
        self._audio_seconds_fed += pcm.shape[0] / 16000.0

        try:
            if self._engine_name == "sravaani":
                text = await run_on_worker(self._session.feed, pcm)
            else:
                text = await self._session.feed(pcm)
        except LlamaSwapError as exc:
            await self._fail_session(f"llama-swap request failed: {exc}")
            return

        if not self._ready_sent and getattr(self._session, "has_decoded", False):
            self._ready_sent = True
            await self._ws.send_json({"type": "status", "state": "ready", "device": None})

        if await self._check_rate_guard():
            return

        if text is not None:
            self._revision += 1
            await self._ws.send_json({"type": "partial", "text": text, "revision": self._revision})

    async def _check_rate_guard(self) -> bool:
        """Catch a capture pipeline whose real audio rate doesn't match what it claims.

        SraVaani-only: its feed() is fast and local, so audio_seconds_fed tracks wall-clock
        closely and a real capture-rate mismatch shows up cleanly. Whisper's feed() can
        block for seconds on a llama-swap round trip (observed up to ~15s cold, several
        seconds warm); during that await no new frames are read, so wall-clock keeps
        advancing while audio_seconds_fed stalls -- a GOOD whisper capture produces the
        exact same low ratio a BAD sravaani capture would, with no way to tell them apart
        from this signal alone. Confirmed live: a real mic session correctly decoded by
        whisper (llama-swap logs showed 200s with real text) still tripped this guard.

        Returns True if the guard tripped (session has been terminated).
        """
        if self._engine_name != "sravaani":
            return False
        if self._started_at is None:
            return False
        wall_elapsed = self._clock() - self._started_at
        if wall_elapsed < RATE_GUARD_MIN_WALL_S:
            return False
        ratio = self._audio_seconds_fed / wall_elapsed
        if RATE_GUARD_RATIO_LOW <= ratio <= RATE_GUARD_RATIO_HIGH:
            return False
        await self._fail_session("browser audio sample-rate mismatch")
        return True

    async def _fail_session(self, message: str) -> None:
        """Send an error, save whatever's already committed (no retry call), and stop.

        Reads the session's already-committed text directly rather than calling
        finalize() again -- finalize() is what just failed (it's what raised
        LlamaSwapError), and retrying the same failing call would just fail again.
        """
        await self._send_error(message)
        text = getattr(self._session, "committed_text", "") if self._session is not None else ""
        if text:
            await self._save_and_send_final(text)
        self._terminated = True
        self._release_gpu_lease()

    async def _handle_stop(self) -> None:
        if self._session is None:
            await self._send_error("stop received before start")
            return

        try:
            text = (
                await run_on_worker(self._session.finalize)
                if self._engine_name == "sravaani"
                else await self._session.finalize()
            )
        except LlamaSwapError as exc:
            await self._fail_session(f"llama-swap request failed: {exc}")
            return

        if self._app_state.settings.debug_save_audio and self._debug_chunks:
            debug_path = save_session_audio(self._debug_chunks, self._engine_name or "unknown")
            logger.info("debug audio saved: %s", debug_path)

        await self._save_and_send_final(text)
        self._release_gpu_lease()

    async def _save_and_send_final(self, text: str) -> None:
        duration_ms = (
            int((self._clock() - self._started_at) * 1000) if self._started_at else None
        )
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
