"""Business logic for CRUD on transcriptions."""

import uuid

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Transcription
from app.schemas import TranscriptionCreate, TranscriptionUpdate


async def list_transcriptions(
    session: AsyncSession, q: str | None, limit: int, offset: int
) -> tuple[list[Transcription], int]:
    """Return a page of transcriptions (newest first) and the total matching count.

    Args:
        session: Active async DB session.
        q: Optional case-insensitive substring filter on title or text.
        limit: Max rows to return.
        offset: Rows to skip.

    Returns:
        A tuple of (page of rows, total matching row count).
    """
    base_stmt = select(Transcription)
    count_stmt = select(func.count()).select_from(Transcription)
    if q:
        escaped = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        pattern = f"%{escaped}%"
        clause = or_(Transcription.title.ilike(pattern), Transcription.text.ilike(pattern))
        base_stmt = base_stmt.where(clause)
        count_stmt = count_stmt.where(clause)

    total = (await session.execute(count_stmt)).scalar_one()
    rows_stmt = base_stmt.order_by(Transcription.created_at.desc()).limit(limit).offset(offset)
    rows = (await session.execute(rows_stmt)).scalars().all()
    return list(rows), total


async def get_transcription(session: AsyncSession, transcription_id: uuid.UUID) -> Transcription | None:
    """Fetch a single transcription by id, or None if it does not exist."""
    return await session.get(Transcription, transcription_id)


async def create_transcription(session: AsyncSession, data: TranscriptionCreate) -> Transcription:
    """Create a manually-entered transcription row (engine='manual')."""
    return await create_from_engine(session, title=data.title, text=data.text, engine="manual")


async def create_from_engine(
    session: AsyncSession,
    title: str,
    text: str,
    engine: str,
    duration_ms: int | None = None,
) -> Transcription:
    """Create a finalized transcription row from a live STT session."""
    row = Transcription(title=title, text=text, raw_text=text, engine=engine, duration_ms=duration_ms)
    session.add(row)
    await session.commit()
    await session.refresh(row)
    return row


async def update_transcription(
    session: AsyncSession, transcription_id: uuid.UUID, data: TranscriptionUpdate
) -> Transcription | None:
    """Apply a partial update to a transcription row; returns None if it does not exist."""
    row = await session.get(Transcription, transcription_id)
    if row is None:
        return None
    if data.title is not None:
        row.title = data.title
    if data.text is not None:
        row.text = data.text
    await session.commit()
    await session.refresh(row)
    return row


async def delete_transcription(session: AsyncSession, transcription_id: uuid.UUID) -> bool:
    """Delete a transcription row; returns False if it did not exist."""
    row = await session.get(Transcription, transcription_id)
    if row is None:
        return False
    await session.delete(row)
    await session.commit()
    return True
