from __future__ import annotations

from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api_gateway.db import StoryAsset, _now


async def save_asset(
    db: AsyncSession,
    *,
    story_id: str,
    role: str,
    path: str,
    mime_type: str,
) -> StoryAsset:
    asset = StoryAsset(
        story_id=story_id,
        role=role,
        path=path,
        mime_type=mime_type,
        created_at=_now(),
    )
    db.add(asset)
    await db.commit()
    await db.refresh(asset)
    return asset


async def list_assets(db: AsyncSession, story_id: str, role: str | None = None) -> list[StoryAsset]:
    q = select(StoryAsset).where(StoryAsset.story_id == story_id)
    if role is not None:
        q = q.where(StoryAsset.role == role)
    result = await db.execute(q)
    return list(result.scalars().all())
