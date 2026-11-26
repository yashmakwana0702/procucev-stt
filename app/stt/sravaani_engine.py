"""In-process SraVaani-0.5-live engine (the default STT backend).

Verified live against the model repo (ARTPARK-IISc/SraVaani-0.5-live, see README.md
"SraVaani API notes" for the full writeup):
  - `model.stream_audio(state, pcm, sampling_rate=16000)` returns the CUMULATIVE transcript
    so far (not a delta) -- so each partial we emit already *is* the full text-so-far; the
    client just replaces whatever it last displayed for this session.
  - `model.finalize(state)` flushes the trailing partial chunk and also returns the full
    cumulative text.
  - `model.set_lookahead_ms(ms)` picks the nearest trained `att_context_size`; this
    checkpoint supports exactly 0/80/480/1040 ms, so 480 ms (the plan's default) is an exact
    match, not a nearest-fit.
  - `model.config.chunk_seconds` (after `set_lookahead_ms`) is the audio chunk the encoder
    actually needs per step: 0.56 s at 480 ms lookahead.
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)

HF_REPO = "ARTPARK-IISc/SraVaani-0.5-live"
SAMPLE_RATE_HZ = 16000


class SraVaaniSession:
    """One live session: owns a StreamState and buffers audio between feed() calls.

    SraVaani recomputes mel features over the whole stream-so-far on every `stream_audio`
    call, so calling it per 100 ms AudioWorklet frame would make per-call cost grow with
    recording length for no accuracy benefit (the model only emits new tokens once a full
    chunk's worth of frames is available anyway). Buffering up to one model chunk's worth
    of new audio before each call keeps this CPU-efficient without changing output.
    """

    def __init__(self, model: object, min_feed_samples: int) -> None:
        self._model = model
        self._min_feed_samples = min_feed_samples
        self._state = model.new_stream()
        self._buffer = np.zeros(0, dtype=np.float32)

    def feed(self, pcm_f32_16k: np.ndarray) -> str | None:
        """Buffer audio; return a new cumulative partial once a full chunk has arrived."""
        self._buffer = np.concatenate([self._buffer, pcm_f32_16k])
        if self._buffer.shape[0] < self._min_feed_samples:
            return None
        text = self._model.stream_audio(self._state, self._buffer, sampling_rate=SAMPLE_RATE_HZ)
        self._buffer = np.zeros(0, dtype=np.float32)
        return text

    def finalize(self) -> str:
        """Flush any buffered audio and the model's trailing chunk; return final text."""
        if self._buffer.shape[0] > 0:
            self._model.stream_audio(self._state, self._buffer, sampling_rate=SAMPLE_RATE_HZ)
            self._buffer = np.zeros(0, dtype=np.float32)
        return self._model.finalize(self._state)


class SraVaaniEngine:
    """Opens SraVaani streaming sessions against one shared, pre-loaded model."""

    name = "sravaani"

    def __init__(self, model: object, lookahead_ms: int) -> None:
        self._model = model
        model.set_lookahead_ms(lookahead_ms)
        self._min_feed_samples = int(model.config.chunk_seconds * SAMPLE_RATE_HZ)

    def open_session(self) -> SraVaaniSession:
        """Start a new streaming session. Must run on the dedicated STT worker thread."""
        return SraVaaniSession(self._model, self._min_feed_samples)


def load_model(hf_token: str, device: str = "cpu") -> object:
    """Download (if needed) and eagerly load the SraVaani TorchScript graph onto `device`.

    Must run on the dedicated worker thread (see worker.run_on_worker) -- this does a real
    disk/network load and a real TorchScript forward pass, not something to run on the
    event loop.
    """
    from transformers import AutoModel

    model = AutoModel.from_pretrained(HF_REPO, trust_remote_code=True, token=hf_token or None)
    model = model.to(device).eval()
    model.new_stream()  # forces _ensure_loaded(): reads the TorchScript graph from disk now
    return model
