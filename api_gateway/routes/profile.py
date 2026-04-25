from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from api_gateway.db import User
from api_gateway.deps import get_current_user, get_db
from api_gateway.repositories.users_repo import get_spotify_connection
from api_gateway.schemas import SpotifyProfile, UserProfile

router = APIRouter(tags=["profile"])


@router.get("/me", response_model=UserProfile)
async def get_me(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> UserProfile:
    conn = await get_spotify_connection(db, current_user.id)

    if conn is None:
        spotify = SpotifyProfile(connected=False)
    else:
        spotify = SpotifyProfile(
            connected=True,
            spotify_user_id=conn.spotify_user_id,
            display_name=conn.display_name,
            avatar_url=conn.avatar_url,
            product=conn.product,
            updated_at=conn.updated_at,
        )

    return UserProfile(
        id=current_user.id,
        display_name=current_user.display_name,
        email=current_user.email,
        locale=current_user.locale,
        avatar_url=current_user.avatar_url,
        spotify=spotify,
    )
