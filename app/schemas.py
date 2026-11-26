"""Pydantic request/response models for the transcriptions API."""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class TranscriptionCreate(BaseModel):
    """Body for manually creating a transcription (engine is always 'manual')."""

    title: str = Field(min_length=1)
    text: str = Field(min_length=1)


class TranscriptionUpdate(BaseModel):
    """Body for a partial update; both fields optional."""

    title: str | None = Field(default=None, min_length=1)
    text: str | None = Field(default=None, min_length=1)


class TranscriptionOut(BaseModel):
    """Full transcription row returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str
    text: str
    raw_text: str | None
    engine: str
    duration_ms: int | None
    created_at: datetime
    updated_at: datetime | None


class TranscriptionPage(BaseModel):
    """Paginated list response."""

    items: list[TranscriptionOut]
    total: int
    limit: int
    offset: int


class HealthStatus(BaseModel):
    """Liveness/readiness of the app's dependencies."""

    db: bool
    llama_swap: bool
