"""Windowed pseudo-streaming Whisper engine via llama-swap's whisper-turbo.

Verified live against llama-swap (see README.md): `POST {LLAMA_SWAP_URL}/v1/audio/transcriptions`
with `file` (multipart WAV) and `model` returns `{"text": "..."}`. `language=hi` warm latency
(2.26s) beats no-language-hint (4.27s) with identical, accurate output on the reference clip --
see `Settings.whisper_language`.

Pacing (when to call `feed()`, at most one request in flight) is the WS handler's job now
(`transcribe_ws.py`'s per-session decode task), not this session's -- see that module's
docstring for why: a session-internal timer/in-flight flag can't prevent the receive loop
itself from stalling on a slow decode, which is the bug P3.1 fixed. `feed()` here just
buffers whatever new audio it's given and decodes immediately; the caller decides when to
call it and with how much.

Unlike SraVaani, this does no local blocking work (no GPU, no torch) -- it's pure async
HTTP I/O, so `feed`/`finalize` are `async def` and the WS handler awaits them directly on
the event loop rather than dispatching to the single STT worker thread (see base.py).
"""

import logging
from io import BytesIO

import httpx
import numpy as np
import soundfile as sf

from app.stt.gpu_lease import GpuLease

logger = logging.getLogger(__name__)

SAMPLE_RATE_HZ = 16000
SEGMENT_COMMIT_S = 25.0  # Whisper's hard ~30s window; commit comfortably under it
SILENCE_RMS_THRESHOLD = 0.01  # below this, skip posting the window (Whisper hallucinates on silence)


class LlamaSwapError(Exception):
    """A llama-swap call failed; callers should surface this to the client and stop."""


def _pcm_to_wav_bytes(samples: np.ndarray) -> bytes:
    buf = BytesIO()
    sf.write(buf, samples, SAMPLE_RATE_HZ, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class WhisperSession:
    """One live session: buffers a ~25s segment, decoding whatever's new each time feed()
    is called (the WS handler's decode task controls that cadence)."""

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        llama_swap_url: str,
        model: str,
        language: str,
        gpu_lease: GpuLease | None,
    ) -> None:
        self._http = http_client
        self._llama_swap_url = llama_swap_url
        self._model = model
        self._language = language
        self._gpu_lease = gpu_lease

        self._committed_parts: list[str] = []
        self._segment = np.zeros(0, dtype=np.float32)
        # The WS handler holds "status: loading" until this flips -- the first call to
        # llama-swap pays its cold-start cost (observed ~15s live; see README), so the
        # client shouldn't be told "ready" before audio can actually get decoded.
        self.has_decoded = False

    @property
    def committed_text(self) -> str:
        """Everything committed so far, space-joined (does not include the open segment)."""
        return " ".join(p for p in self._committed_parts if p)

    async def feed(self, pcm_f32_16k: np.ndarray) -> str | None:
        """Buffer new audio into the open segment and decode it now.

        Called by the WS handler's decode task, at most once per in-flight call by
        construction (that task is a single sequential loop) -- no internal pacing or
        in-flight tracking needed here.
        """
        self._segment = np.concatenate([self._segment, pcm_f32_16k])

        if self._segment.shape[0] / SAMPLE_RATE_HZ >= SEGMENT_COMMIT_S:
            await self._commit_segment()
            return self.committed_text

        rms = float(np.sqrt(np.mean(self._segment**2))) if self._segment.size else 0.0
        if rms < SILENCE_RMS_THRESHOLD:
            return None  # silent window: skip posting it (Whisper hallucinates on silence)

        segment_text = await self._decode(self._segment)
        parts = [*self._committed_parts, segment_text]
        return " ".join(p for p in parts if p)

    async def finalize(self) -> str:
        """Decode whatever's left in the open segment and return everything committed."""
        if self._segment.shape[0] > 0:
            await self._commit_segment()
        return self.committed_text

    async def _commit_segment(self) -> None:
        text = await self._decode(self._segment)
        if text:
            self._committed_parts.append(text)
        self._segment = np.zeros(0, dtype=np.float32)

    async def _decode(self, samples: np.ndarray) -> str:
        if self._gpu_lease is not None:
            self._gpu_lease.ensure_off_gpu()

        files = {"file": ("segment.wav", _pcm_to_wav_bytes(samples), "audio/wav")}
        data = {"model": self._model}
        if self._language:
            data["language"] = self._language
        try:
            resp = await self._http.post(
                f"{self._llama_swap_url}/v1/audio/transcriptions", files=files, data=data
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise LlamaSwapError(str(exc)) from exc
        self.has_decoded = True
        return resp.json().get("text", "").strip()


class WhisperEngine:
    """Opens windowed-pseudo-streaming Whisper sessions against llama-swap."""

    name = "whisper"

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        llama_swap_url: str,
        model: str,
        language: str,
        gpu_lease: GpuLease | None = None,
    ) -> None:
        self._http = http_client
        self._llama_swap_url = llama_swap_url
        self._model = model
        self._language = language
        self._gpu_lease = gpu_lease

    def open_session(self) -> WhisperSession:
        """Start a new windowed-streaming session."""
        return WhisperSession(self._http, self._llama_swap_url, self._model, self._language, self._gpu_lease)
