"""WS /ws/transcribe flow tests against FakeSTTEngine (no torch, no model weights)."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import app
from app.models import Transcription
from tests.fakes import AsyncFakeSTTEngine, FakeSTTEngine

pytestmark = pytest.mark.asyncio(loop_scope="session")

SILENT_FRAME = np.zeros(1600, dtype="<i2").tobytes()  # 100 ms @ 16 kHz


def _install_fake_engine(startup_delay_s: float = 0.0) -> None:
    app.state.settings = Settings(stt_default_engine="sravaani")
    app.state.stt_engines = {"sravaani": FakeSTTEngine(startup_delay_s=startup_delay_s)}
    app.state.gpu_lease = None


async def test_start_frames_stop_saves_row_with_increasing_revisions():
    _install_fake_engine()
    with TestClient(app) as test_client, test_client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "engine": "sravaani", "title": "Hinglish test"})
        assert ws.receive_json() == {"type": "status", "state": "loading", "device": None}
        assert ws.receive_json() == {"type": "status", "state": "ready", "device": None}

        revisions = []
        for _ in range(3):
            ws.send_bytes(SILENT_FRAME)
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
    _install_fake_engine(startup_delay_s=0.2)
    with TestClient(app) as test_client, test_client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "engine": "sravaani"})
        assert ws.receive_json()["state"] == "loading"

        # Sent while the (fake) engine is still "loading" on the worker thread -- must not
        # be dropped once the session becomes ready.
        for _ in range(3):
            ws.send_bytes(SILENT_FRAME)

        assert ws.receive_json()["state"] == "ready"

        partials = [ws.receive_json() for _ in range(3)]
        assert [p["type"] for p in partials] == ["partial", "partial", "partial"]
        assert [p["text"] for p in partials] == ["partial-1", "partial-2", "partial-3"]

        ws.send_json({"type": "stop"})
        final = ws.receive_json()
        assert final["text"] == "final-after-3"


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


async def test_rate_guard_does_not_apply_to_whisper():
    """Regression: a slow (whisper-like) feed() must not trip the rate guard.

    Live repro: a real mic session decoded correctly by whisper (llama-swap logs showed
    200s with real text) still got killed with "browser audio sample-rate mismatch",
    because whisper's feed() blocks on a multi-second llama-swap round trip -- during that
    await, wall-clock keeps advancing while audio_seconds_fed stalls, producing the exact
    same low ratio a real capture-rate bug would. The guard is sravaani-only; this uses the
    same 3x-mismatch clock as the sravaani trip test above and asserts it does NOT fire.
    """
    app.state.settings = Settings(stt_default_engine="whisper")
    app.state.stt_engines = {"whisper": AsyncFakeSTTEngine()}
    app.state.gpu_lease = None
    app.state.ws_clock = _TickingFakeClock(step_s=0.05)

    with TestClient(app) as test_client, test_client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "engine": "whisper"})
        assert ws.receive_json()["state"] == "loading"

        # Unlike sravaani, whisper's "ready" is deferred until the first decode succeeds
        # (AsyncFakeSTTSession.has_decoded is True from the start, so that's the very next
        # frame) -- send one frame first, then expect ready+partial, not ready alone.
        ws.send_bytes(SILENT_FRAME)
        assert ws.receive_json()["state"] == "ready"
        assert ws.receive_json()["type"] == "partial"

        for _ in range(80):
            ws.send_bytes(SILENT_FRAME)
            msg = ws.receive_json()
            assert msg["type"] == "partial"  # never "error"

        ws.send_json({"type": "stop"})
        final = ws.receive_json()
        assert final["type"] == "final"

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
            msg = ws.receive_json()
            assert msg["type"] == "partial"

        ws.send_json({"type": "stop"})
        final = ws.receive_json()
        assert final["type"] == "final"

    del app.state.ws_clock
