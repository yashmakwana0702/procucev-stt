"""Optional debug aid: save a WS session's received audio as a WAV (DEBUG_SAVE_AUDIO=true)."""

import datetime
import os
import uuid

import numpy as np
import soundfile as sf

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DEBUG_DIR = os.path.join(PROJECT_ROOT, "debug")
SAMPLE_RATE_HZ = 16000


def save_session_audio(pcm_chunks: list[np.ndarray], engine_name: str) -> str:
    """Write the concatenated float32 16 kHz mono audio to debug/<timestamp>_<engine>.wav.

    Returns the path written to. Callers must already have checked DEBUG_SAVE_AUDIO.
    """
    os.makedirs(DEBUG_DIR, exist_ok=True)
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S")
    filename = f"{timestamp}_{engine_name}_{uuid.uuid4().hex[:8]}.wav"
    path = os.path.join(DEBUG_DIR, filename)
    audio = np.concatenate(pcm_chunks) if pcm_chunks else np.zeros(0, dtype=np.float32)
    sf.write(path, audio, SAMPLE_RATE_HZ)
    return path
