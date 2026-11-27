"""WS /ws/transcribe: live transcription per the contract in docs/PLAN.md.

Client->server: text `{"type":"start","engine":"sravaani"|"whisper","title"?,"sampleRate"?}`,
binary PCM16 LE frames, text `{"type":"stop"}`.
Server->client: `{"type":"status","state":"loading"|"ready","device"}`,
`{"type":"partial","text","revision"}`, `{"type":"final","text","revision","transcription_id"}`,
`{"type":"error","message"}`.

P3.1 architecture note (receive/decode decoupling): the receive loop (`run`) ONLY decodes
PCM16 bytes and appends to a pending-audio buffer -- it never awaits engine work. A single
background "decode task" per session, started once the session is ready, does the actual
`feed()` calls on its own tick: sleep, check for new audio, run one step, send a partial.

This matters because engine calls can be slow (Whisper's llama-swap round trip observed
2-15s; see README). If the RECEIVE loop awaited `feed()` directly (P3's design), it would
stall reading new frames for the whole call -- frames would queue up, and once the slow call
finally returned, *every* queued-but-unprocessed frame would immediately look "due" for
another decode, firing one call per backlogged frame instead of one per tick. Decoupling
receive from decode fixes both problems at once: receive never blocks (so the rate guard's
audio-seconds-received tracks real time accurately again, for both engines), and the decode
task is a single sequential loop, so there is still at most one request in flight per
session by construction -- no explicit in-flight flag needed anywhere.

Frames that arrive before the engine/session is ready are buffered and fed once ready, so
the first second of audio is never lost.

P4 carry-over: on `stop`, the in-flight decode step (if any) is *cancelled*, not awaited to
completion -- `finalize()` re-decodes the whole segment regardless, so an in-flight partial's
result is superseded either way. See `_cancel_decode_task`.
"""

import asyncio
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
# session start is noisy. Counts audio seconds at RECEIVE time (never at decode time), so
# it's accurate for both engines regardless of how slow a given engine's decode call is.
RATE_GUARD_MIN_WALL_S = 3.0
RATE_GUARD_RATIO_LOW = 0.8
RATE_GUARD_RATIO_HIGH = 1.2

# How often the decode task wakes up to check for new audio. SraVaani's own session already
# gates real decode work on its ~0.56s model chunk size, so a short tick just lets it see
# new audio promptly; Whisper has no such internal gate, so its tick IS the window interval.
SRAVAANI_TICK_S = 0.1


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
        self._audio_seconds_received = 0.0
        self._terminated = False

        self._pending_audio: list[np.ndarray] = []
        self._decode_task: asyncio.Task | None = None
        self._tick_s = SRAVAANI_TICK_S
        self._slot_acquired = False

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
            await self._cancel_decode_task()
            self._release_gpu_lease()
            if self._slot_acquired:
                self._app_state.active_sessions = max(
                    0, getattr(self._app_state, "active_sessions", 1) - 1
                )
                self._slot_acquired = False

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

        # Public-exposure guardrail (P5): no auth, so cap simultaneous sessions so one
        # browser tab can't monopolize the 4 GB GPU / single STT worker thread.
        max_sessions = self._app_state.settings.max_concurrent_sessions
        active = getattr(self._app_state, "active_sessions", 0)
        if active >= max_sessions:
            await self._send_error("server busy, try again")
            return
        self._app_state.active_sessions = active + 1
        self._slot_acquired = True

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
        self._ready = True  # accept/buffer frames now regardless of the client-visible status

        if engine_name == "whisper":
            self._tick_s = self._app_state.settings.window_interval_ms / 1000.0
            # "ready" is held back until the first llama-swap call actually succeeds (cold
            # start observed ~15s live) -- see _run_step's has_decoded check.
            self._ready_sent = False
        else:
            self._tick_s = SRAVAANI_TICK_S
            await self._ws.send_json({"type": "status", "state": "ready", "device": device})
            self._ready_sent = True

        for frame in self._buffered_frames:
            self._append_received_frame(frame)
        self._buffered_frames.clear()

        self._decode_task = asyncio.create_task(self._decode_loop())

    async def _handle_frame(self, raw: bytes) -> None:
        if not self._ready:
            self._buffered_frames.append(raw)
            return
        self._append_received_frame(raw)
        # Read the clock exactly once per frame and share it: app.state.ws_clock in tests
        # is a step counter that advances on every call, not a fixed "now" -- calling it
        # twice per frame would silently double wall-clock's advance rate relative to
        # audio_seconds_received and corrupt both checks below.
        now = self._clock()
        if await self._check_rate_guard(now):
            return
        await self._check_max_duration(now)

    async def _check_max_duration(self, now: float) -> bool:
        """Public-exposure guardrail (P5): auto-finalize a session past MAX_RECORDING_S
        instead of letting a no-auth public link hold a slot open indefinitely.

        Returns True if the cutoff fired (session has been wrapped up and terminated).
        """
        if self._started_at is None:
            return False
        max_s = self._app_state.settings.max_recording_s
        if now - self._started_at < max_s:
            return False
        await self._handle_stop()
        self._terminated = True
        return True

    def _append_received_frame(self, raw: bytes) -> None:
        """Decode PCM and buffer it. Never awaits engine work -- see module docstring."""
        pcm = _pcm16_bytes_to_f32(raw)
        if self._app_state.settings.debug_save_audio:
            self._debug_chunks.append(pcm)
        self._audio_seconds_received += pcm.shape[0] / 16000.0
        self._pending_audio.append(pcm)

    def _take_pending_audio(self) -> np.ndarray:
        if not self._pending_audio:
            return np.zeros(0, dtype=np.float32)
        chunks, self._pending_audio = self._pending_audio, []
        return np.concatenate(chunks)

    async def _decode_loop(self) -> None:
        """One decode step per tick, never more than one in flight (sequential by construction).

        Ended by cancellation (see _cancel_decode_task), not a flag: on stop, whatever step
        is in flight gets cancelled outright rather than awaited to completion, since
        finalize() re-decodes the whole segment anyway -- the in-flight partial's result is
        superseded either way, so there's no reason to wait for it.
        """
        while True:
            await asyncio.sleep(self._tick_s)
            audio = self._take_pending_audio()
            if audio.size == 0:
                continue
            await self._run_step(audio)
            if self._terminated:
                return

    async def _cancel_decode_task(self) -> None:
        """Cancel the decode task and await it, so its in-flight step's httpx request is
        actually aborted (not left to finish in the background) and asyncio never logs a
        "Task exception was never retrieved" warning for it.
        """
        if self._decode_task is None:
            return
        task, self._decode_task = self._decode_task, None
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception as exc:  # noqa: BLE001 - best-effort cleanup of a cancelled task
            logger.warning("decode task raised during cancellation cleanup: %r", exc)

    async def _run_step(self, audio: np.ndarray) -> None:
        try:
            if self._engine_name == "sravaani":
                text = await run_on_worker(self._session.feed, audio)
            else:
                text = await self._session.feed(audio)
        except LlamaSwapError as exc:
            await self._fail_session(f"llama-swap request failed: {exc}", from_decode_loop=True)
            return

        if not self._ready_sent and getattr(self._session, "has_decoded", False):
            self._ready_sent = True
            await self._ws.send_json({"type": "status", "state": "ready", "device": None})

        if text is not None:
            self._revision += 1
            await self._ws.send_json({"type": "partial", "text": text, "revision": self._revision})

    async def _check_rate_guard(self, now: float) -> bool:
        """Catch a capture pipeline whose real audio rate doesn't match what it claims.

        Audio seconds are counted at receive time (see _append_received_frame), so this is
        accurate regardless of how slow the engine's own decode calls are -- it no longer
        matters whether the engine is sravaani or whisper.

        Returns True if the guard tripped (session has been terminated).
        """
        if self._started_at is None:
            return False
        wall_elapsed = now - self._started_at
        if wall_elapsed < RATE_GUARD_MIN_WALL_S:
            return False
        ratio = self._audio_seconds_received / wall_elapsed
        if RATE_GUARD_RATIO_LOW <= ratio <= RATE_GUARD_RATIO_HIGH:
            return False
        await self._fail_session("browser audio sample-rate mismatch")
        return True

    async def _fail_session(self, message: str, *, from_decode_loop: bool = False) -> None:
        """Send an error, save whatever's already committed, and stop the session.

        Reads the session's already-committed text directly rather than calling
        finalize() again -- if this was reached via a llama-swap failure, finalize() is
        what just failed, and retrying the same failing call would just fail again.
        """
        await self._send_error(message)
        text = getattr(self._session, "committed_text", "") if self._session is not None else ""
        if text:
            await self._save_and_send_final(text)
        self._terminated = True
        self._release_gpu_lease()
        if not from_decode_loop:
            # Called from the receive loop: cancel the decode task ourselves. (Called FROM
            # the decode loop, it's already about to return on its own -- awaiting/cancelling
            # our own currently-running task here would deadlock.)
            await self._cancel_decode_task()
        try:
            await self._ws.close()
        except Exception:  # noqa: BLE001 - may already be closing/closed
            pass

    async def _handle_stop(self) -> None:
        if self._session is None:
            await self._send_error("stop received before start")
            return

        # Cancel whatever decode step is in flight rather than awaiting it to completion --
        # finalize() below re-decodes the whole segment anyway, so an in-flight partial's
        # result is superseded either way. Target stop->final is ~one decode (finalize's),
        # not "wait for the in-flight step, then also decode again."
        await self._cancel_decode_task()
        if self._terminated:
            return  # the decode loop's last step already failed + closed everything

        remaining = self._take_pending_audio()
        try:
            if remaining.size > 0:
                if self._engine_name == "sravaani":
                    await run_on_worker(self._session.feed, remaining)
                else:
                    await self._session.feed(remaining)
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
        """Save the final transcript, unless there's nothing to save (P5.1: a session that
        captured no speech -- e.g. silence, or stopped immediately -- shouldn't leave an
        empty row in the history)."""
        self._revision += 1
        if not (text or "").strip():
            await self._ws.send_json(
                {"type": "final", "text": "", "revision": self._revision, "transcription_id": None}
            )
            return

        duration_ms = (
            int((self._clock() - self._started_at) * 1000) if self._started_at else None
        )
        async for db in get_session():
            row = await transcription_service.create_from_engine(
                db,
                title=self._title or "Untitled",
                text=text,
                engine=self._engine_name or "sravaani",
                duration_ms=duration_ms,
            )
            transcription_id = row.id
            break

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
