"""In-process async job queue — single worker coroutine."""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from api_gateway.db import Job, _now

logger = logging.getLogger(__name__)

_QUEUE_MAXSIZE = 100


class QueueFullError(Exception):
    """Raised when the in-process worker queue is full."""


_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=_QUEUE_MAXSIZE)


def enqueue(job_id: str, job_type: str, story_id: str | None = None) -> None:
    try:
        _queue.put_nowait({"job_id": job_id, "job_type": job_type, "story_id": story_id})
    except asyncio.QueueFull as exc:
        logger.warning("Worker queue full (size=%d); rejecting job %s", _queue.qsize(), job_id)
        raise QueueFullError("Worker queue is full") from exc


async def recover_running_jobs(session_maker) -> None:
    """Mark jobs that were left in 'running' state (process crash) as failed."""
    async with session_maker() as db:
        await db.execute(
            update(Job)
            .where(Job.status == "running")
            .values(
                status="failed",
                error_message="Process restarted while job was running.",
                finished_at=_now(),
            )
        )
        await db.commit()


async def start_worker(session_maker) -> None:
    """Single worker coroutine — consumes jobs from the queue one at a time."""
    from api_gateway.workers import tasks

    logger.info("Worker started")
    while True:
        item = await _queue.get()
        job_id = item["job_id"]
        job_type = item["job_type"]
        story_id = item.get("story_id")
        logger.info("Dispatching job %s type=%s", job_id, job_type)
        try:
            await tasks.dispatch(job_id=job_id, job_type=job_type, story_id=story_id, session_maker=session_maker)
        except Exception:
            logger.exception("Unhandled error dispatching job %s", job_id)
        finally:
            _queue.task_done()
