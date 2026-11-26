"""One-off measurement: stream_audio() call latency on CPU at 10s/60s/120s of continuous
audio, to check whether per-call cost grows materially as a session gets longer (SraVaani
recomputes mel features over the whole buffered stream on every call -- see README.md).

Not a pytest test: this is a performance measurement to report, not something to assert
and keep green. Run with:
    conda run -n procucev-stt python scripts/measure_sravaani_latency.py
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import get_settings  # noqa: E402
from app.stt.sravaani_engine import SAMPLE_RATE_HZ, load_model  # noqa: E402

MARKS_S = [10, 60, 120]


def main() -> None:
    settings = get_settings()
    if not settings.hf_token:
        print("HF_TOKEN not set; cannot load real SraVaani weights.")
        return

    print("Loading SraVaani onto CPU...")
    model = load_model(settings.hf_token, "cpu")
    model.set_lookahead_ms(settings.sravaani_lookahead_ms)
    chunk_samples = int(model.config.chunk_seconds * SAMPLE_RATE_HZ)
    print(f"chunk_seconds={model.config.chunk_seconds:.2f}s  chunk_samples={chunk_samples}")

    # Synthetic continuous audio (speech-like content doesn't change matmul/feature-extract
    # cost, only the token stream) -- a low-amplitude sine avoids any silence-detection
    # shortcut the model might have.
    rng = np.random.default_rng(0)
    state = model.new_stream()

    elapsed_audio_s = 0.0
    next_mark_idx = 0
    results = []
    t_run_start = time.perf_counter()

    while next_mark_idx < len(MARKS_S):
        chunk = (0.05 * np.sin(2 * np.pi * 220 * np.arange(chunk_samples) / SAMPLE_RATE_HZ)).astype(
            np.float32
        )
        chunk += rng.normal(0, 0.01, size=chunk_samples).astype(np.float32)

        t0 = time.perf_counter()
        model.stream_audio(state, chunk, sampling_rate=SAMPLE_RATE_HZ)
        call_latency_ms = (time.perf_counter() - t0) * 1000

        elapsed_audio_s += chunk_samples / SAMPLE_RATE_HZ

        while next_mark_idx < len(MARKS_S) and elapsed_audio_s >= MARKS_S[next_mark_idx]:
            results.append((MARKS_S[next_mark_idx], elapsed_audio_s, call_latency_ms))
            print(
                f"mark={MARKS_S[next_mark_idx]:>3}s  "
                f"actual_elapsed={elapsed_audio_s:6.2f}s  "
                f"this_call_latency={call_latency_ms:7.1f} ms"
            )
            next_mark_idx += 1

    total_wall_s = time.perf_counter() - t_run_start
    print(f"\nTotal wall time to simulate {elapsed_audio_s:.0f}s of audio: {total_wall_s:.1f}s")
    if len(results) >= 2:
        first_latency = results[0][2]
        last_latency = results[-1][2]
        growth = last_latency / first_latency if first_latency else float("inf")
        print(f"Latency growth {MARKS_S[0]}s -> {MARKS_S[-1]}s: {growth:.1f}x")


if __name__ == "__main__":
    main()
