"""WS /ws/transcribe flow tests against FakeSTTEngine (no torch, no model weights)."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import app
from app.models import Transcription
from tests.fakes import FakeSTTEngine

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
