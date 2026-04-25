from __future__ import annotations

import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api_gateway.db import Story, _now


async def create_story(
    db: AsyncSession,
    *,
    user_id: str,
    language: str,
    context_text: str,
    output_type: str,
    source_story_id: str | None = None,
) -> Story:
    retention = _now() + datetime.timedelta(hours=24)
    story = Story(
        user_id=user_id,
        status="pending",
        language=language,
        context_text=context_text,
        output_type=output_type,
        source_retention_until=retention,
        source_story_id=source_story_id,
        created_at=_now(),
        updated_at=_now(),
    )
    db.add(story)
    await db.commit()
    await db.refresh(story)
    return story


async def get_story(db: AsyncSession, story_id: str, user_id: str) -> Story | None:
    return await db.scalar(
        select(Story).where(
            Story.id == story_id,
            Story.user_id == user_id,
            Story.status != "deleted",
        )
    )


async def list_stories(db: AsyncSession, user_id: str) -> list[Story]:
    result = await db.execute(
        select(Story)
        .where(Story.user_id == user_id, Story.status != "deleted")
        .order_by(Story.created_at.desc())
    )
    return list(result.scalars().all())


async def update_story(db: AsyncSession, story_id: str, **kwargs) -> None:
    from sqlalchemy import update as sa_update

    kwargs["updated_at"] = _now()
    await db.execute(sa_update(Story).where(Story.id == story_id).values(**kwargs))
    await db.commit()


async def delete_story(db: AsyncSession, story_id: str, user_id: str) -> bool:
    story = await get_story(db, story_id, user_id)
    if story is None:
        return False
    await update_story(db, story_id, status="deleted")
    return True
