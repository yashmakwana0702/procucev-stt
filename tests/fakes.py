"""Test doubles for the STT engine seam (app.stt.base.STTEngine/STTSession)."""

import asyncio
import time


class FakeSTTSession:
    """Deterministic fake session: one partial per feed(), by default.

    `startup_delay_s` simulates engine warm-up time (used to test that frames arriving
    before the session is "ready" get buffered server-side, not dropped).
    """

    def __init__(self, startup_delay_s: float = 0.0) -> None:
        if startup_delay_s:
            time.sleep(startup_delay_s)
        self.fed_count = 0
        self.total_samples = 0

    def feed(self, pcm_f32_16k) -> str | None:
        self.fed_count += 1
        self.total_samples += len(pcm_f32_16k)
        return f"partial-{self.fed_count}"

    def finalize(self) -> str:
        return f"final-after-{self.fed_count}"


class FakeSTTEngine:
    """Fake STTEngine; one open_session() per WS connection."""

    name = "sravaani"

    def __init__(self, startup_delay_s: float = 0.0) -> None:
        self._startup_delay_s = startup_delay_s
        self.last_session: FakeSTTSession | None = None

    def open_session(self) -> FakeSTTSession:
        self.last_session = FakeSTTSession(self._startup_delay_s)
        return self.last_session


class SilentFakeSTTSession:
    """Simulates an engine that heard no speech: feed() never returns a partial,
    finalize() returns empty text (P5.1: empty transcripts must not be persisted)."""

    def __init__(self) -> None:
        self.fed_count = 0

    def feed(self, pcm_f32_16k) -> str | None:
        self.fed_count += 1
        return None

    def finalize(self) -> str:
        return ""


class SilentFakeSTTEngine:
    """Fake STTEngine whose sessions never produce any text."""

    name = "sravaani"

    def open_session(self) -> SilentFakeSTTSession:
        return SilentFakeSTTSession()


class AsyncFakeSTTSession:
    """Like FakeSTTSession, but async -- stands in for a whisper-shaped session (the WS
    handler awaits non-sravaani sessions directly instead of dispatching to the worker
    thread; see app/stt/base.py).
    """

    def __init__(self) -> None:
        self.fed_count = 0
        self.has_decoded = True
        self.committed_text = ""

    async def feed(self, pcm_f32_16k) -> str | None:
        self.fed_count += 1
        self.committed_text = f"partial-{self.fed_count}"
        return self.committed_text

    async def finalize(self) -> str:
        return f"final-after-{self.fed_count}"


class AsyncFakeSTTEngine:
    """Fake async STTEngine, e.g. registered under app.state.stt_engines["whisper"]."""

    name = "whisper"

    def open_session(self) -> AsyncFakeSTTSession:
        return AsyncFakeSTTSession()


class SlowAsyncFakeSTTSession:
    """Simulates a slow backend call (e.g. Whisper's multi-second llama-swap round trip).

    feed() sleeps for `step_sleep_s` before returning -- used to prove the WS handler's
    decode task, not its receive loop, absorbs that latency (the P3.1 fix).
    """

    def __init__(self, step_sleep_s: float) -> None:
        self._step_sleep_s = step_sleep_s
        self.decode_count = 0
        self.total_samples_decoded = 0
        self.has_decoded = False
        self.committed_text = ""

    async def feed(self, pcm_f32_16k) -> str | None:
        await asyncio.sleep(self._step_sleep_s)
        self.decode_count += 1
        self.total_samples_decoded += len(pcm_f32_16k)
        self.has_decoded = True
        self.committed_text = f"decoded-{self.decode_count}"
        return self.committed_text

    async def finalize(self) -> str:
        # Mirrors the real WhisperSession: finalize() does its own decode call (committing
        # whatever's left in the open segment), so it costs ~one step too.
        await asyncio.sleep(self._step_sleep_s)
        self.decode_count += 1
        self.has_decoded = True
        self.committed_text = f"decoded-{self.decode_count}"
        return self.committed_text


class SlowAsyncFakeSTTEngine:
    """Opens SlowAsyncFakeSTTSession instances; keeps a reference to the latest for
    test introspection (decode_count etc.)."""

    name = "whisper"

    def __init__(self, step_sleep_s: float = 2.0) -> None:
        self._step_sleep_s = step_sleep_s
        self.last_session: SlowAsyncFakeSTTSession | None = None

    def open_session(self) -> SlowAsyncFakeSTTSession:
        self.last_session = SlowAsyncFakeSTTSession(self._step_sleep_s)
        return self.last_session
