"""Application settings loaded from environment / .env."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the procucev-stt backend.

    All fields map 1:1 to the contract in docs/PLAN.md. Fields unused by the
    current phase (e.g. SraVaani/llama-swap settings before P2-P4 land) are
    kept here so the config shape never has to migrate mid-project.
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    database_url: str = "postgresql+asyncpg://procucev:procucev@localhost:5432/procucev_stt"

    llama_swap_url: str = "http://localhost:8081"
    hf_token: str = ""

    stt_default_engine: Literal["sravaani", "whisper"] = "sravaani"
    sravaani_lookahead_ms: int = 480

    gpu_idle_ttl_s: int = 120
    device: Literal["auto", "cuda", "cpu"] = "auto"

    # P5 public-exposure guardrail: the app has no auth, so a hard cap on simultaneous live
    # sessions keeps a public link from being able to monopolize the 4 GB GPU / one STT
    # worker thread. A WS start beyond this gets {"type":"error","message":"server busy,
    # try again"} instead of being accepted.
    max_concurrent_sessions: int = 2

    whisper_model: str = "whisper-turbo"
    # Verified live against llama-swap: language="hi" warm latency 2.26s vs 4.27s with no
    # language hint (skips Whisper's own language-detection pass) on the same reference
    # clip, both producing identical, accurate text. Hindi+English is this app's primary
    # use case, so default to the faster, equally-accurate explicit hint.
    whisper_language: str = "hi"
    window_interval_ms: int = 1000
    max_recording_s: int = 120

    tts_model: str = "kokoro"
    # Verified live against llama-swap: GET /v1/audio/voices?model=kokoro returns an empty
    # list on this build, but POST /v1/audio/speech happily synthesizes with any standard
    # Kokoro voice id. hf_alpha (Hindi) confirmed working on the reference sentence; default
    # to it since Hindi+English is this app's primary use case (same reasoning as
    # WHISPER_LANGUAGE=hi above).
    tts_voice: str = "hf_alpha"

    # Debugging aid only: when true, each /ws/transcribe session's received audio is saved
    # as a WAV under debug/ (gitignored) for comparing what the server actually received
    # against what was spoken. Off by default; never enable in a deployed/shared instance.
    debug_save_audio: bool = False


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide cached Settings instance."""
    return Settings()
