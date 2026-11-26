"""The STT engine seam: one Protocol, implemented by sravaani/whisper/FakeEngine."""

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
