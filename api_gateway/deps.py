"""FastAPI dependency providers."""
from __future__ import annotations

import datetime
from typing import AsyncGenerator

from fastapi import Cookie, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api_gateway.db import Session, User, _ensure_utc


async def get_db(request: Request) -> AsyncGenerator[AsyncSession, None]:
    async with request.app.state.session_maker() as db:
        yield db


async def get_current_user(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> User:
    from api_gateway.settings import settings

    sid = request.cookies.get(settings.SESSION_COOKIE_NAME)
    if not sid:
        raise HTTPException(status_code=401, detail="Not authenticated")

    now = datetime.datetime.now(datetime.timezone.utc)
    # Load all sessions for this sid and filter in Python to handle naive/aware datetimes
    # (SQLite returns naive datetimes; Postgres returns aware ones)
    row = await db.scalar(select(Session).where(Session.sid == sid))
    if row is not None and _ensure_utc(row.expires_at) <= now:
        row = None
    if row is None:
        raise HTTPException(status_code=401, detail="Session expired or invalid")

    user = await db.get(User, row.user_id)
    if user is None:
        raise HTTPException(status_code=401, detail="User not found")

    return user
