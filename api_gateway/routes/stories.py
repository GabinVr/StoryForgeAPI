from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from api_gateway.db import User
from api_gateway.deps import get_current_user, get_db
from api_gateway.repositories import jobs_repo, stories_repo
from api_gateway.schemas import JobStatus, StoryDetail, StorySummary, SpotifyTrack
from api_gateway.services import story_service
from api_gateway.settings import settings

router = APIRouter(prefix="/stories", tags=["stories"])


def _story_image_url(story_id: str) -> str:
    return f"/stories/{story_id}/image"


def _story_download_url(story_id: str) -> str:
    return f"/stories/{story_id}/download"


def _story_to_summary(story) -> StorySummary:
    track = None
    if story.track_data:
        track = SpotifyTrack(**story.track_data)
    return StorySummary(
        id=story.id,
        status=story.status,
        language=story.language,
        context_text=story.context_text,
        created_at=story.created_at,
        image_url=_story_image_url(story.id) if story.image_path else None,
        download_url=_story_download_url(story.id) if story.image_path else None,
        source_story_id=story.source_story_id,
        track=track,
    )


def _story_to_detail(story) -> StoryDetail:
    summary = _story_to_summary(story)
    return StoryDetail(
        **summary.model_dump(),
        updated_at=story.updated_at,
        source_retention_until=story.source_retention_until,
    )


@router.post("", status_code=202, response_model=JobStatus)
async def create_story(
    context: Annotated[str, Form()],
    language: Annotated[str, Form()],
    images: Annotated[list[UploadFile], File()],
    output_type: Annotated[str, Form()] = "montage",
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> JobStatus:
    if not images:
        raise HTTPException(status_code=422, detail="At least one image is required")
    job = await story_service.create_story(
        db,
        user=current_user,
        context=context,
        language=language,
        output_type=output_type,
        images=images,
    )
    return JobStatus(
        id=job.id,
        story_id=job.story_id,
        job_type=job.job_type,
        status=job.status,
        error_message=job.error_message,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
    )


@router.get("", response_model=list[StorySummary])
async def list_stories(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[StorySummary]:
    stories = await stories_repo.list_stories(db, current_user.id)
    return [_story_to_summary(s) for s in stories]


@router.get("/{story_id}", response_model=StoryDetail)
async def get_story(
    story_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> StoryDetail:
    story = await story_service.require_story_owner(db, story_id, current_user)
    return _story_to_detail(story)


@router.delete("/{story_id}", status_code=204)
async def delete_story(
    story_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> None:
    deleted = await stories_repo.delete_story(db, story_id, current_user.id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Story not found")


@router.post("/{story_id}/regenerate-image", status_code=202, response_model=JobStatus)
async def regenerate_image(
    story_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> JobStatus:
    import datetime
    from api_gateway.db import _now
    from api_gateway.workers.runner import QueueFullError, enqueue

    story = await story_service.require_story_owner(db, story_id, current_user)

    if story.output_type == "song":
        raise HTTPException(status_code=409, detail="Song-only stories have no image to regenerate")

    from api_gateway.db import _ensure_utc
    if _ensure_utc(story.source_retention_until) < _now():
        raise HTTPException(status_code=409, detail="Source images have expired")

    job = await jobs_repo.create_job(db, user_id=current_user.id, story_id=story_id, job_type="regenerate_image")
    try:
        enqueue(job.id, "regenerate_image", story_id)
    except QueueFullError as exc:
        raise HTTPException(status_code=503, detail="Worker queue is full; retry shortly") from exc
    return JobStatus(
        id=job.id,
        story_id=job.story_id,
        job_type=job.job_type,
        status=job.status,
        error_message=job.error_message,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
    )


@router.post("/{story_id}/regenerate-music", status_code=202, response_model=JobStatus)
async def regenerate_music(
    story_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> JobStatus:
    from api_gateway.workers.runner import QueueFullError, enqueue

    story = await story_service.require_story_owner(db, story_id, current_user)
    job = await jobs_repo.create_job(db, user_id=current_user.id, story_id=story_id, job_type="regenerate_music")
    try:
        enqueue(job.id, "regenerate_music", story_id)
    except QueueFullError as exc:
        raise HTTPException(status_code=503, detail="Worker queue is full; retry shortly") from exc
    return JobStatus(
        id=job.id,
        story_id=job.story_id,
        job_type=job.job_type,
        status=job.status,
        error_message=job.error_message,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
    )
