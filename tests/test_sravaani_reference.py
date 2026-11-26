"""Opt-in (pytest -m slow): compares model.transcribe() offline vs the same audio pushed
through /ws/transcribe as 100 ms PCM16 frames, using the REAL SraVaani weights.

This isolates the streaming/feed path from the capture path: if offline and streaming
disagree by more than tiny floating-point noise, the bug is in how we buffer/feed audio
into stream_audio, not in resampling, the mic, or the worklet.

Requires HF_TOKEN (downloads/loads ~900 MB of real weights) -- never part of the default
GPU-free suite; run explicitly with `pytest -m slow tests/test_sravaani_reference.py -s`.
"""

import difflib
import os

import numpy as np
import pytest
import torchaudio
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import app
from app.stt.gpu_lease import GpuLease
from app.stt.sravaani_engine import SraVaaniEngine, load_model

pytestmark = [pytest.mark.slow]

REFERENCE_WAV = r"C:\work\expirement\indic_bench\samples\parler__hinglish_mixed.wav"
REFERENCE_TEXT = "आपका order confirm हो गया है, और delivery कल evening तक हो जाएगी।"
SAMPLE_RATE_HZ = 16000

_settings = get_settings()
pytestmark.append(
    pytest.mark.skipif(not _settings.hf_token, reason="needs a real HF_TOKEN + SraVaani weights")
)


def _load_reference_audio() -> np.ndarray:
    """Load the reference clip and resample to 16 kHz mono with proper anti-aliasing."""
    waveform, sr = torchaudio.load(REFERENCE_WAV)  # (channels, samples)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != SAMPLE_RATE_HZ:
        waveform = torchaudio.functional.resample(
            waveform, sr, SAMPLE_RATE_HZ, resampling_method="sinc_interp_kaiser"
        )
    return waveform.squeeze(0).numpy().astype(np.float32)


@pytest.fixture(scope="module")
def real_model():
    model = load_model(_settings.hf_token, "cpu")
    model.set_lookahead_ms(480)
    return model


def test_offline_vs_streaming_transcripts_agree(real_model):
    audio = _load_reference_audio()

    offline_text = real_model.transcribe([audio])[0]
    print(f"\n[reference]  {REFERENCE_TEXT}")
    print(f"[offline]    {offline_text}")

    app.state.settings = Settings(stt_default_engine="sravaani", hf_token=_settings.hf_token)
    engine = SraVaaniEngine(real_model, 480)
    app.state.stt_engines = {"sravaani": engine}
    app.state.gpu_lease = GpuLease(
        model=real_model,
        llama_swap_url="http://unused.invalid",
        gpu_idle_ttl_s=120,
        device_setting="cpu",
        http_client=None,
        cuda_available=lambda: False,
    )

    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    frame_samples = int(SAMPLE_RATE_HZ * 0.1)  # 100 ms frames, matching the real AudioWorklet

    with TestClient(app) as test_client, test_client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "engine": "sravaani", "title": "reference A/B"})
        assert ws.receive_json()["state"] == "loading"
        assert ws.receive_json()["state"] == "ready"

        for start in range(0, len(pcm16), frame_samples):
            frame = pcm16[start : start + frame_samples]
            if len(frame) == 0:
                continue
            ws.send_bytes(frame.tobytes())

        ws.send_json({"type": "stop"})
        streaming_text = None
        while True:
            msg = ws.receive_json()
            if msg["type"] == "final":
                streaming_text = msg["text"]
                break

    print(f"[streaming]  {streaming_text}")

    ratio = difflib.SequenceMatcher(None, offline_text, streaming_text).ratio()
    print(f"[similarity] {ratio:.3f}")
    assert ratio > 0.9, (
        f"offline vs streaming diverge (ratio={ratio:.3f}); the feed/buffering path is "
        f"likely wrong.\noffline:   {offline_text}\nstreaming: {streaming_text}"
    )
