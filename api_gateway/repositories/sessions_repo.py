from __future__ import annotations

import datetime
import secrets

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from api_gateway.db import Session, _ensure_utc, _now
from api_gateway.settings import settings


async def create_session(db: AsyncSession, user_id: str) -> Session:
    sid = secrets.token_urlsafe(32)
    expires_at = _now() + datetime.timedelta(days=settings.SESSION_TTL_DAYS)
    session = Session(sid=sid, user_id=user_id, expires_at=expires_at, created_at=_now())
    db.add(session)
    await db.commit()
    await db.refresh(session)
    return session


async def get_valid_session(db: AsyncSession, sid: str) -> Session | None:
    row = await db.scalar(select(Session).where(Session.sid == sid))
    if row is not None and _ensure_utc(row.expires_at) <= _now():
        return None
    return row


async def delete_session(db: AsyncSession, sid: str) -> None:
    await db.execute(delete(Session).where(Session.sid == sid))
    await db.commit()
