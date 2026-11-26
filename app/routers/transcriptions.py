"""REST endpoints for CRUD on transcriptions."""

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import get_session
from app.schemas import TranscriptionCreate, TranscriptionOut, TranscriptionPage, TranscriptionUpdate
from app.services import transcription_service

router = APIRouter(prefix="/api/transcriptions", tags=["transcriptions"])


@router.get("", response_model=TranscriptionPage)
async def list_transcriptions(
    q: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    session: AsyncSession = Depends(get_session),
) -> TranscriptionPage:
    """List transcriptions, newest first, optionally filtered by title/text."""
    rows, total = await transcription_service.list_transcriptions(session, q, limit, offset)
    return TranscriptionPage(
        items=[TranscriptionOut.model_validate(r) for r in rows], total=total, limit=limit, offset=offset
    )


@router.get("/{transcription_id}", response_model=TranscriptionOut)
async def get_transcription(
    transcription_id: uuid.UUID, session: AsyncSession = Depends(get_session)
) -> TranscriptionOut:
    """Fetch a single transcription by id."""
    row = await transcription_service.get_transcription(session, transcription_id)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="transcription not found")
    return TranscriptionOut.model_validate(row)


@router.post("", response_model=TranscriptionOut, status_code=status.HTTP_201_CREATED)
async def create_transcription(
    data: TranscriptionCreate, session: AsyncSession = Depends(get_session)
) -> TranscriptionOut:
    """Create a manually-entered transcription."""
    row = await transcription_service.create_transcription(session, data)
    return TranscriptionOut.model_validate(row)


@router.patch("/{transcription_id}", response_model=TranscriptionOut)
async def update_transcription(
    transcription_id: uuid.UUID,
    data: TranscriptionUpdate,
    session: AsyncSession = Depends(get_session),
) -> TranscriptionOut:
    """Partially update a transcription's title/text."""
    row = await transcription_service.update_transcription(session, transcription_id, data)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="transcription not found")
    return TranscriptionOut.model_validate(row)


@router.delete("/{transcription_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_transcription(
    transcription_id: uuid.UUID, session: AsyncSession = Depends(get_session)
) -> None:
    """Delete a transcription."""
    deleted = await transcription_service.delete_transcription(session, transcription_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="transcription not found")
