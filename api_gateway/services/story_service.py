"""Orchestrates story creation: save assets, create job, enqueue."""
from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import HTTPException, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from api_gateway.db import User
from api_gateway.repositories import assets_repo, jobs_repo, stories_repo
from api_gateway.settings import settings
from api_gateway.workers.runner import QueueFullError, enqueue


async def create_story(
    db: AsyncSession,
    *,
    user: User,
    context: str,
    language: str,
    output_type: str,
    images: list[UploadFile],
):
    if output_type not in ("montage", "song"):
        raise HTTPException(status_code=422, detail="output_type must be 'montage' or 'song'")

    from api_gateway.repositories.users_repo import get_spotify_connection
    conn = await get_spotify_connection(db, user.id)
    if conn is None:
        raise HTTPException(status_code=403, detail="Spotify connection required")

    story = await stories_repo.create_story(
        db,
        user_id=user.id,
        language=language,
        context_text=context,
        output_type=output_type,
    )

    storage = Path(settings.STORAGE_ROOT) / "sources" / story.id
    storage.mkdir(parents=True, exist_ok=True)

    for img in images:
        ext = Path(img.filename or "image.jpg").suffix or ".jpg"
        filename = f"{uuid.uuid4()}{ext}"
        dest = storage / filename
        content = await img.read()
        dest.write_bytes(content)
        await assets_repo.save_asset(
            db,
            story_id=story.id,
            role="source",
            path=str(dest),
            mime_type=img.content_type or "image/jpeg",
        )

    job = await jobs_repo.create_job(
        db,
        user_id=user.id,
        story_id=story.id,
        job_type="create",
    )
    try:
        enqueue(job.id, "create", story.id)
    except QueueFullError as exc:
        raise HTTPException(status_code=503, detail="Worker queue is full; retry shortly") from exc
    return job


async def require_story_owner(db: AsyncSession, story_id: str, user: User):
    story = await stories_repo.get_story(db, story_id, user.id)
    if story is None:
        raise HTTPException(status_code=404, detail="Story not found")
    return story
