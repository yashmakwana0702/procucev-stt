"""Test doubles for the STT engine seam (app.stt.base.STTEngine/STTSession)."""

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

    def feed(self, pcm_f32_16k) -> str | None:
        self.fed_count += 1
        return f"partial-{self.fed_count}"

    def finalize(self) -> str:
        return f"final-after-{self.fed_count}"


class FakeSTTEngine:
    """Fake STTEngine; one open_session() per WS connection."""

    name = "sravaani"

    def __init__(self, startup_delay_s: float = 0.0) -> None:
        self._startup_delay_s = startup_delay_s

    def open_session(self) -> FakeSTTSession:
        return FakeSTTSession(self._startup_delay_s)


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
