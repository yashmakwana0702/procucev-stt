"""WhisperEngine unit tests: httpx.MockTransport stands in for llama-swap. No real audio,
no network, no model weights.

Pacing/in-flight-serialization is now the WS handler's job (its per-session decode task),
not WhisperSession's -- see tests/test_ws_transcribe.py for that behavior. These tests cover
WhisperSession/WhisperEngine in isolation: feed() decodes whatever it's given immediately.
"""

import httpx
import numpy as np
import pytest

from app.stt.whisper_engine import LlamaSwapError, WhisperEngine

pytestmark = pytest.mark.asyncio(loop_scope="session")

SAMPLE_RATE_HZ = 16000


def _loud_chunk(seconds: float) -> np.ndarray:
    """Audible synthetic audio (above the silence RMS threshold)."""
    n = int(seconds * SAMPLE_RATE_HZ)
    return (0.3 * np.sin(2 * np.pi * 220 * np.arange(n) / SAMPLE_RATE_HZ)).astype(np.float32)


def _silent_chunk(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE_HZ), dtype=np.float32)


def _make_engine(handler, gpu_lease=None) -> WhisperEngine:
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return WhisperEngine(
        http_client=http_client,
        llama_swap_url="https://llm.example.ts.net",
        model="whisper-turbo",
        language="hi",
        gpu_lease=gpu_lease,
    )


def _text_response(text: str, status_code: int = 200) -> httpx.Response:
    return httpx.Response(status_code, json={"text": text})


async def test_feed_decodes_immediately_and_commit_prepends_to_later_previews():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return _text_response(f"segment{len(calls)}")

    engine = _make_engine(handler)
    session = engine.open_session()

    partial1 = await session.feed(_loud_chunk(0.2))
    assert partial1 == "segment1"  # ephemeral preview of the still-open segment
    assert len(calls) == 1

    # Simulate a segment commit (manually, to avoid waiting for the real 25s boundary).
    # This is its own decode call (segment2) -- window partials are previews, not commits.
    await session._commit_segment()  # noqa: SLF001 - direct unit test of segment commit
    assert session.committed_text == "segment2"

    partial2 = await session.feed(_loud_chunk(0.2))
    assert partial2 == "segment2 segment3"  # committed segment prepended to the new preview


async def test_silent_window_is_not_posted():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return _text_response("should not happen")

    engine = _make_engine(handler)
    session = engine.open_session()

    result = await session.feed(_silent_chunk(0.5))
    assert result is None
    assert calls == []  # silent window skipped, never posted


async def test_segment_commits_at_25_seconds():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return _text_response(f"segment{len(calls)}")

    engine = _make_engine(handler)
    session = engine.open_session()

    # Feed just under 25s: no commit yet (just an ephemeral preview decode).
    result = await session.feed(_loud_chunk(24.9))
    assert result == "segment1"
    assert session.committed_text == ""

    # Cross the 25s boundary: commits, independent of anything else.
    result = await session.feed(_loud_chunk(0.2))
    assert result == "segment2"
    assert session.committed_text == "segment2"


async def test_llama_swap_500_raises_llama_swap_error_not_crash():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="internal error")

    engine = _make_engine(handler)
    session = engine.open_session()

    with pytest.raises(LlamaSwapError):
        await session.feed(_loud_chunk(0.2))


async def test_decode_calls_gpu_lease_ensure_off_gpu_before_each_call():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return _text_response("ok")

    class FakeLease:
        def __init__(self) -> None:
            self.ensure_off_gpu_calls = 0

        def ensure_off_gpu(self) -> bool:
            self.ensure_off_gpu_calls += 1
            return False

    lease = FakeLease()
    engine = _make_engine(handler, gpu_lease=lease)
    session = engine.open_session()

    await session.feed(_loud_chunk(0.2))
    assert lease.ensure_off_gpu_calls == 1


async def test_finalize_joins_committed_and_open_segment():
    def handler(request: httpx.Request) -> httpx.Response:
        body = request.read()
        assert b"RIFF" in body  # a real WAV was posted
        return _text_response("final chunk")

    engine = _make_engine(handler)
    session = engine.open_session()

    assert session.has_decoded is False  # WS handler holds "ready" until this flips
    text = await session.finalize()
    assert text == ""  # nothing was ever fed; nothing to finalize
    assert session.has_decoded is False

    await session.feed(_loud_chunk(0.5))
    text = await session.finalize()
    assert text == "final chunk"
    assert session.has_decoded is True
