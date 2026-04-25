from __future__ import annotations

from sqlalchemy import select, update as sa_update
from sqlalchemy.ext.asyncio import AsyncSession

from api_gateway.db import Job, _now


async def create_job(
    db: AsyncSession,
    *,
    user_id: str,
    story_id: str | None,
    job_type: str,
) -> Job:
    job = Job(
        user_id=user_id,
        story_id=story_id,
        job_type=job_type,
        status="queued",
        created_at=_now(),
    )
    db.add(job)
    await db.commit()
    await db.refresh(job)
    return job


async def get_job(db: AsyncSession, job_id: str, user_id: str) -> Job | None:
    return await db.scalar(
        select(Job).where(Job.id == job_id, Job.user_id == user_id)
    )


async def mark_running(db: AsyncSession, job_id: str) -> None:
    await db.execute(
        sa_update(Job)
        .where(Job.id == job_id)
        .values(status="running", started_at=_now())
    )
    await db.commit()


async def mark_succeeded(db: AsyncSession, job_id: str, story_id: str | None = None) -> None:
    values: dict = {"status": "succeeded", "finished_at": _now()}
    if story_id is not None:
        values["story_id"] = story_id
    await db.execute(sa_update(Job).where(Job.id == job_id).values(**values))
    await db.commit()


async def mark_failed(db: AsyncSession, job_id: str, error_message: str) -> None:
    await db.execute(
        sa_update(Job)
        .where(Job.id == job_id)
        .values(status="failed", error_message=error_message[:500], finished_at=_now())
    )
    await db.commit()
