"""WS /ws/transcribe flow tests against fake engines (no torch, no model weights).

P3.1 architecture note: the WS handler's receive loop never awaits engine work -- a
per-session background decode task does that on its own tick (see transcribe_ws.py's
module docstring). That means partials arrive on the decode task's cadence, not 1:1 with
frames sent; tests that care about a specific number of partials space their sends slightly
further apart than the relevant tick interval (SRAVAANI_TICK_S = 0.1s) so each frame lands
in its own tick, instead of asserting an exact frame-to-partial correspondence.
"""

import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import app
from app.models import Transcription
from tests.fakes import AsyncFakeSTTEngine, FakeSTTEngine, SilentFakeSTTEngine, SlowAsyncFakeSTTEngine

pytestmark = pytest.mark.asyncio(loop_scope="session")

SILENT_FRAME = np.zeros(1600, dtype="<i2").tobytes()  # 100 ms @ 16 kHz
SRAVAANI_TICK_S = 0.1  # must match transcribe_ws.SRAVAANI_TICK_S


def _install_fake_engine(startup_delay_s: float = 0.0) -> FakeSTTEngine:
    app.state.settings = Settings(stt_default_engine="sravaani")
    engine = FakeSTTEngine(startup_delay_s=startup_delay_s)
    app.state.stt_engines = {"sravaani": engine}
    app.state.gpu_lease = None
    app.state.active_sessions = 0  # app.state persists across tests; reset for isolation
    return engine


async def test_start_frames_stop_saves_row_with_increasing_revisions():
    _install_fake_engine()
    with TestClient(app) as test_client, test_client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "engine": "sravaani", "title": "Hinglish test"})
        assert ws.receive_json() == {"type": "status", "state": "loading", "device": None}
        assert ws.receive_json() == {"type": "status", "state": "ready", "device": None}

        revisions = []
        for _ in range(3):
            ws.send_bytes(SILENT_FRAME)
            time.sleep(SRAVAANI_TICK_S * 1.5)  # land each frame in its own decode tick
            msg = ws.receive_json()
            assert msg["type"] == "partial"
            revisions.append(msg["revision"])

        assert revisions == sorted(revisions)
        assert len(set(revisions)) == len(revisions)  # strictly increasing, no stale repeats

        ws.send_json({"type": "stop"})
        final = ws.receive_json()
        assert final["type"] == "final"
        assert final["revision"] > revisions[-1]
        assert final["text"] == "final-after-3"
        transcription_id = final["transcription_id"]

    from app.db import _session_factory

    async with _session_factory() as session:
        row = await session.get(Transcription, transcription_id)
    assert row is not None
    assert row.title == "Hinglish test"
    assert row.engine == "sravaani"
    assert row.duration_ms is not None and row.duration_ms >= 0


async def test_frames_during_startup_are_buffered_not_lost():
    engine = _install_fake_engine(startup_delay_s=0.3)
    with TestClient(app) as test_client, test_client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "engine": "sravaani"})
        assert ws.receive_json()["state"] == "loading"

        # Sent while the (fake) engine is still "loading" (open_session() blocked on the
        # worker thread) -- must not be dropped once the session becomes ready. They all
        # land in app._pending_audio before the decode task even starts, so the first tick
        # sees them as one combined chunk, not three separate ones.
        for _ in range(3):
            ws.send_bytes(SILENT_FRAME)

        assert ws.receive_json()["state"] == "ready"

        msg = ws.receive_json()
        assert msg["type"] == "partial"

        ws.send_json({"type": "stop"})
        final = ws.receive_json()
        assert final["type"] == "final"

    # All 3 frames' worth of audio reached the engine, combined or not.
    assert engine.last_session.total_samples == 3 * 1600


async def test_unknown_engine_sends_error():
    _install_fake_engine()
    with TestClient(app) as test_client, test_client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "engine": "not-a-real-engine"})
        msg = ws.receive_json()
        assert msg["type"] == "error"


class _TickingFakeClock:
    """Advances by a fixed step each call -- deterministic without real sleeping."""

    def __init__(self, step_s: float) -> None:
        self._now = 0.0
        self._step_s = step_s

    def __call__(self) -> float:
        self._now += self._step_s
        return self._now


async def test_rate_guard_trips_when_audio_arrives_at_3x_real_time():
    _install_fake_engine()
    # Each frame carries 100 ms of audio; a 0.05s clock step means ~3s of (fake) wall-clock
    # passes every 60 frames while 6s of audio has been fed -- a 2x mismatch, well outside
    # the 0.8-1.2 allowed ratio, without the test actually waiting 3 real seconds.
    app.state.ws_clock = _TickingFakeClock(step_s=0.05)

    with TestClient(app) as test_client, test_client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "engine": "sravaani", "sampleRate": 48000})
        assert ws.receive_json()["state"] == "loading"
        assert ws.receive_json()["state"] == "ready"

        msg = None
        for _ in range(80):
            ws.send_bytes(SILENT_FRAME)
            msg = ws.receive_json()
            if msg["type"] == "error":
                break

        assert msg["type"] == "error"
        assert msg["message"] == "browser audio sample-rate mismatch"

    del app.state.ws_clock


async def test_rate_guard_applies_to_whisper_too():
    """Re-enabled for both engines in P3.1: receive-time counting means a real capture-rate
    mismatch shows up for whisper now too, since receive no longer stalls on its decode
    calls (the thing that made the old whisper-only exemption necessary)."""
    app.state.settings = Settings(stt_default_engine="whisper")
    app.state.stt_engines = {"whisper": AsyncFakeSTTEngine()}
    app.state.gpu_lease = None
    app.state.active_sessions = 0
    app.state.ws_clock = _TickingFakeClock(step_s=0.05)

    with TestClient(app) as test_client, test_client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "engine": "whisper"})
        assert ws.receive_json()["state"] == "loading"

        msg = None
        for _ in range(80):
            ws.send_bytes(SILENT_FRAME)
            msg = ws.receive_json()
            if msg["type"] == "error":
                break

        assert msg["type"] == "error"
        assert msg["message"] == "browser audio sample-rate mismatch"

    del app.state.ws_clock


async def test_rate_guard_does_not_trip_at_normal_real_time_rate():
    _install_fake_engine()
    # Audio and (fake) wall-clock advance at the same pace -- ratio stays ~1.0, no trip.
    app.state.ws_clock = _TickingFakeClock(step_s=0.1)

    with TestClient(app) as test_client, test_client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "engine": "sravaani"})
        assert ws.receive_json()["state"] == "loading"
        assert ws.receive_json()["state"] == "ready"

        for _ in range(50):
            ws.send_bytes(SILENT_FRAME)
            time.sleep(SRAVAANI_TICK_S * 1.5)
            msg = ws.receive_json()
            assert msg["type"] == "partial"

        ws.send_json({"type": "stop"})
        final = ws.receive_json()
        assert final["type"] == "final"

    del app.state.ws_clock


async def test_slow_decode_does_not_stall_receive_or_pile_up_or_trip_rate_guard():
    """The core P3.1 fix: a slow (whisper-shaped) feed() must not (a) block the receive
    loop long enough to fire the rate guard, or (b) turn into one decode call per
    backlogged frame once it catches up. Decode count should track wall-clock/tick-cycle
    time, not the number of frames sent; stop->final should be about one more decode step,
    not however long draining a backlog would take.

    Live repro this fixes: a real mic session correctly decoded by whisper still got killed
    by the rate guard, because the old architecture's receive loop stalled on each slow
    feed() call -- see README's "Rate guard" section for the full story.
    """
    app.state.settings = Settings(stt_default_engine="whisper", window_interval_ms=500)
    engine = SlowAsyncFakeSTTEngine(step_sleep_s=2.0)
    app.state.stt_engines = {"whisper": engine}
    app.state.gpu_lease = None
    app.state.active_sessions = 0

    with TestClient(app) as test_client, test_client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "engine": "whisper"})
        assert ws.receive_json()["state"] == "loading"

        send_start = time.monotonic()
        n_frames = 60  # 6s of audio at 100ms/frame, sent at real-time mic cadence
        for _ in range(n_frames):
            ws.send_bytes(SILENT_FRAME)
            time.sleep(0.1)
        send_elapsed = time.monotonic() - send_start
        assert send_elapsed < 8.0  # sending ~6s of audio took ~6s, not longer

        ws.send_json({"type": "stop"})
        stop_sent_at = time.monotonic()
        final = ws.receive_json()
        while final["type"] not in ("final", "error"):  # drain any still-queued partials
            final = ws.receive_json()
        stop_to_final_s = time.monotonic() - stop_sent_at

    assert final["type"] == "final"  # not "error" -- the rate guard never fired
    # The in-flight step is cancelled (not awaited), so worst case is "feed the leftover,
    # then finalize" (<=2s each) = ~2 decode latencies, nowhere near the ~60-decode-call
    # backlog the pre-P3.1 architecture would have produced for 60 queued frames (~120s).
    assert stop_to_final_s < 5.0

    session = engine.last_session
    # 60 frames over ~6s with a (tick=0.5s + step=2s) cycle, plus finalize's own decode:
    # ~2-7 decode calls, not ~60. (Exactly how much audio each completed call carries varies
    # with cancellation timing, so this test doesn't assert a sample-count total -- that's
    # covered precisely by test_stop_cancels_in_flight_decode_instead_of_awaiting_it instead.)
    assert 1 <= session.decode_count <= 7


async def test_stop_cancels_in_flight_decode_instead_of_awaiting_it():
    """P4 carry-over: stop->final should be ~one decode (finalize's), not two (awaiting the
    in-flight step to completion, THEN also finalizing) -- the in-flight step's result is
    superseded by finalize() either way, so there's no reason to wait for it.
    """
    app.state.settings = Settings(stt_default_engine="whisper", window_interval_ms=50)
    engine = SlowAsyncFakeSTTEngine(step_sleep_s=2.0)
    app.state.stt_engines = {"whisper": engine}
    app.state.gpu_lease = None
    app.state.active_sessions = 0

    with TestClient(app) as test_client, test_client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "engine": "whisper"})
        assert ws.receive_json()["state"] == "loading"

        ws.send_bytes(SILENT_FRAME)
        # Long enough for the 50ms-tick decode loop to have definitely picked up the frame
        # and started its 2s step (not just long enough in theory -- TestClient's
        # cross-thread blocking portal adds its own scheduling latency, so leave real margin).
        time.sleep(0.5)
        ws.send_json({"type": "stop"})  # stop lands while that 2s step is in flight
        stop_sent_at = time.monotonic()

        final = ws.receive_json()
        while final["type"] not in ("final", "error"):
            final = ws.receive_json()
        stop_to_final_s = time.monotonic() - stop_sent_at

    assert final["type"] == "final"
    # ~one step (2s, finalize's own decode), not two (~4s: await the in-flight step, then
    # also finalize).
    assert 1.5 <= stop_to_final_s < 3.0


async def test_third_concurrent_session_gets_server_busy_error():
    """P5 public-exposure guardrail: no auth, so cap simultaneous sessions."""
    engine = _install_fake_engine()
    app.state.settings = Settings(stt_default_engine="sravaani", max_concurrent_sessions=2)

    with TestClient(app) as test_client:
        with (
            test_client.websocket_connect("/ws/transcribe") as ws1,
            test_client.websocket_connect("/ws/transcribe") as ws2,
        ):
            ws1.send_json({"type": "start", "engine": "sravaani"})
            assert ws1.receive_json()["state"] == "loading"
            assert ws1.receive_json()["state"] == "ready"

            ws2.send_json({"type": "start", "engine": "sravaani"})
            assert ws2.receive_json()["state"] == "loading"
            assert ws2.receive_json()["state"] == "ready"

            with test_client.websocket_connect("/ws/transcribe") as ws3:
                ws3.send_json({"type": "start", "engine": "sravaani"})
                msg = ws3.receive_json()
                assert msg == {"type": "error", "message": "server busy, try again"}

            ws1.send_json({"type": "stop"})
            ws1.receive_json()
            ws2.send_json({"type": "stop"})
            ws2.receive_json()

    assert app.state.active_sessions == 0  # released cleanly, no leak
    assert engine.last_session.fed_count == 0  # never touched; rejected before opening


async def test_max_recording_duration_auto_finalizes_without_client_stop():
    """P5 public-exposure guardrail: MAX_RECORDING_S auto-wraps-up a session instead of
    letting a no-auth public link hold a slot open indefinitely.
    """
    engine = _install_fake_engine()
    app.state.settings = Settings(stt_default_engine="sravaani", max_recording_s=3)
    # Audio and (fake) wall-clock advance in lockstep (step_s == frame duration), so the
    # cutoff fires deterministically once >= 3s of session time has been simulated,
    # without the test waiting 3 real seconds.
    app.state.ws_clock = _TickingFakeClock(step_s=0.1)

    with TestClient(app) as test_client, test_client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "engine": "sravaani"})
        assert ws.receive_json()["state"] == "loading"
        assert ws.receive_json()["state"] == "ready"

        msg = None
        for _ in range(50):  # 5s of (fake) session time at 0.1s/frame -- well past the 3s cap
            ws.send_bytes(SILENT_FRAME)
            msg = ws.receive_json()
            if msg["type"] == "final":
                break

        assert msg["type"] == "final"  # auto-finalized, not a client-sent stop

    del app.state.ws_clock


async def test_empty_transcript_is_not_persisted():
    """P5.1: a session that captured no speech (silence, or stopped immediately) must not
    leave an empty row in the history.
    """
    app.state.settings = Settings(stt_default_engine="sravaani")
    app.state.stt_engines = {"sravaani": SilentFakeSTTEngine()}
    app.state.gpu_lease = None
    app.state.active_sessions = 0

    with TestClient(app) as test_client, test_client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "engine": "sravaani"})
        assert ws.receive_json()["state"] == "loading"
        assert ws.receive_json()["state"] == "ready"

        ws.send_bytes(SILENT_FRAME)
        time.sleep(SRAVAANI_TICK_S * 1.5)

        ws.send_json({"type": "stop"})
        final = ws.receive_json()

    assert final == {"type": "final", "text": "", "revision": final["revision"], "transcription_id": None}

    from sqlalchemy import select

    from app.db import _session_factory

    async with _session_factory() as session:
        rows = (await session.execute(select(Transcription))).scalars().all()
    assert rows == []  # nothing got persisted
