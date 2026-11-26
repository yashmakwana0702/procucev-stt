"""The STT engine seam: one Protocol, implemented by sravaani/whisper/FakeEngine.

`feed`/`finalize` may be sync or async depending on the engine's execution model:
SraVaani does real blocking torch/GPU work, so its session's methods are sync and the WS
handler dispatches them onto the single dedicated worker thread (worker.run_on_worker).
Whisper only does async HTTP I/O against llama-swap (no local blocking work), so its
session's methods are `async def` and the WS handler awaits them directly on the event
loop instead. The WS handler picks the calling convention per engine name.
"""

from typing import Protocol

import numpy as np


class STTSession(Protocol):
    """One live transcription session (one WS connection's lifetime)."""

    def feed(self, pcm_f32_16k: np.ndarray) -> str | None:
        """Push 16 kHz mono float32 PCM; return a new partial transcript, or None."""
        ...

    def finalize(self) -> str:
        """Flush any buffered audio and return the final transcript."""
        ...


class STTEngine(Protocol):
    """A transcription backend; opens sessions."""

    name: str

    def open_session(self) -> STTSession:
        """Start a new live transcription session."""
        ...
