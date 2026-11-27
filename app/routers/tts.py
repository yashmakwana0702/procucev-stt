"""POST /api/tts: proxy to llama-swap's kokoro speech endpoint.

Never exposes the llama-swap URL or any upstream error detail to the client -- only a
short, generic message.
"""

from fastapi import APIRouter, HTTPException, Request, Response, status
from pydantic import BaseModel, Field

from app.stt.gpu_lease import GpuLease
from app.tts.kokoro_client import KokoroClient, KokoroUnknownVoiceError, KokoroUpstreamError

router = APIRouter(prefix="/api", tags=["tts"])


class TTSRequest(BaseModel):
    """Body for POST /api/tts."""

    text: str = Field(min_length=1, max_length=1000)
    voice: str | None = None


@router.post("/tts")
async def synthesize_speech(payload: TTSRequest, request: Request) -> Response:
    """Synthesize speech via llama-swap's kokoro model; returns raw audio bytes."""
    app_state = request.app.state
    client: KokoroClient = app_state.kokoro_client
    voice = payload.voice or app_state.settings.tts_voice

    try:
        await client.validate_voice(voice)
    except KokoroUnknownVoiceError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="unknown voice") from exc

    lease: GpuLease | None = getattr(app_state, "gpu_lease", None)
    if lease is not None:
        lease.ensure_off_gpu()

    try:
        audio_bytes, content_type = await client.synthesize(payload.text, voice)
    except KokoroUnknownVoiceError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="unknown voice") from exc
    except KokoroUpstreamError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="speech synthesis failed") from exc

    return Response(content=audio_bytes, media_type=content_type)
