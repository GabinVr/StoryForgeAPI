from __future__ import annotations

import datetime

from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from api_gateway.db import SpotifyConnection, User, _now


async def get_or_create_user_by_spotify(
    db: AsyncSession,
    *,
    spotify_user_id: str,
    display_name: str | None,
    email: str | None,
    avatar_url: str | None,
    access_token: str,
    refresh_token: str,
    expires_at: datetime.datetime,
    product: str | None,
) -> User:
    conn_row = await db.scalar(
        select(SpotifyConnection).where(SpotifyConnection.spotify_user_id == spotify_user_id)
    )

    now = _now()
    if conn_row is None:
        user = User(
            display_name=display_name,
            email=email,
            avatar_url=avatar_url,
            created_at=now,
            updated_at=now,
        )
        db.add(user)
        await db.flush()

        conn = SpotifyConnection(
            user_id=user.id,
            spotify_user_id=spotify_user_id,
            display_name=display_name,
            avatar_url=avatar_url,
            product=product,
            access_token=access_token,
            refresh_token=refresh_token,
            expires_at=expires_at,
            updated_at=now,
        )
        db.add(conn)
    else:
        user = await db.get(User, conn_row.user_id)
        conn_row.display_name = display_name
        conn_row.avatar_url = avatar_url
        conn_row.product = product
        conn_row.access_token = access_token
        conn_row.refresh_token = refresh_token
        conn_row.expires_at = expires_at
        conn_row.updated_at = now
        user.updated_at = now

    await db.commit()
    await db.refresh(user)
    return user


async def get_spotify_connection(db: AsyncSession, user_id: str) -> SpotifyConnection | None:
    return await db.scalar(
        select(SpotifyConnection).where(SpotifyConnection.user_id == user_id)
    )


async def get_user_by_email(db: AsyncSession, email: str) -> User | None:
    return await db.scalar(select(User).where(User.email == email))


async def get_first_user(db: AsyncSession) -> User | None:
    """Return any user — useful for single-tenant CLI workflows."""
    return await db.scalar(select(User).order_by(User.created_at))
