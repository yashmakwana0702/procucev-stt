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

    whisper_model: str = "whisper-turbo"
    window_interval_ms: int = 1000
    max_recording_s: int = 120

    tts_model: str = "kokoro"
    tts_voice: str = ""

    # Debugging aid only: when true, each /ws/transcribe session's received audio is saved
    # as a WAV under debug/ (gitignored) for comparing what the server actually received
    # against what was spoken. Off by default; never enable in a deployed/shared instance.
    debug_save_audio: bool = False


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide cached Settings instance."""
    return Settings()
