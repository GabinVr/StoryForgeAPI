"""Worker task implementations."""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from api_gateway.settings import settings

logger = logging.getLogger(__name__)


async def dispatch(job_id: str, job_type: str, story_id: str | None, session_maker) -> None:
    if job_type == "create":
        await create_story(job_id=job_id, story_id=story_id, session_maker=session_maker)
    elif job_type == "regenerate_image":
        await regenerate_image(job_id=job_id, story_id=story_id, session_maker=session_maker)
    elif job_type == "regenerate_music":
        await regenerate_music(job_id=job_id, story_id=story_id, session_maker=session_maker)
    else:
        logger.warning("Unknown job_type=%s for job %s", job_type, job_id)


async def create_story(job_id: str, story_id: str | None, session_maker) -> None:
    from api_gateway.repositories import assets_repo, jobs_repo, stories_repo
    from api_gateway.services import image_service, recommender_service

    async with session_maker() as db:
        await jobs_repo.mark_running(db, job_id)
        story = await db.get(__import__("api_gateway.db", fromlist=["Story"]).Story, story_id)

    try:
        async with session_maker() as db:
            story = await db.get(__import__("api_gateway.db", fromlist=["Story"]).Story, story_id)
            source_assets = await assets_repo.list_assets(db, story_id, role="source")
            image_paths = [a.path for a in source_assets]

            output_dir = Path(settings.STORAGE_ROOT) / "outputs" / story_id

            if story.output_type == "montage" and len(image_paths) >= 2:
                # Give the recommender its own session so it doesn't contend
                # with the outer transaction while montage runs in an executor.
                async def _recommend_with_own_session():
                    async with session_maker() as rec_db:
                        return await recommender_service.recommend(
                            rec_db,
                            context_text=story.context_text,
                            image_paths=image_paths,
                        )

                montage_coro = image_service.run_montage_pipeline(
                    context_text=story.context_text,
                    language=story.language,
                    image_paths=image_paths,
                    output_dir=output_dir,
                )
                image_path, track_data = await asyncio.gather(
                    montage_coro, _recommend_with_own_session(), return_exceptions=False
                )
            else:
                # song-only: either output_type=song OR montage with <2 images
                if story.output_type == "montage":
                    logger.info(
                        "Montage requested with %d image(s) — falling back to song-only",
                        len(image_paths),
                        extra={
                            "story_id": story_id,
                            "event": "create_story.montage_fallback",
                        },
                    )
                image_path = None
                track_data = await recommender_service.recommend(
                    db,
                    context_text=story.context_text,
                    image_paths=image_paths,
                )

            if image_path:
                await assets_repo.save_asset(
                    db, story_id=story_id, role="output", path=image_path, mime_type="image/png"
                )

            await stories_repo.update_story(
                db,
                story_id,
                status="ready",
                image_path=image_path,
                track_data=track_data,
            )
            await jobs_repo.mark_succeeded(db, job_id, story_id=story_id)
            logger.info(
                "create_story succeeded",
                extra={"job_id": job_id, "story_id": story_id, "event": "create_story.success"},
            )

    except Exception as exc:
        logger.exception(
            "create_story failed",
            extra={"job_id": job_id, "story_id": story_id, "event": "create_story.failure"},
        )
        async with session_maker() as db:
            from api_gateway.repositories import jobs_repo as jr, stories_repo as sr
            await jr.mark_failed(db, job_id, str(exc))
            await sr.update_story(db, story_id, status="failed")


async def regenerate_image(job_id: str, story_id: str | None, session_maker) -> None:
    from api_gateway.repositories import assets_repo, jobs_repo, stories_repo
    from api_gateway.services import image_service

    async with session_maker() as db:
        await jobs_repo.mark_running(db, job_id)

    try:
        async with session_maker() as db:
            from api_gateway.db import Story
            story = await db.get(Story, story_id)
            source_assets = await assets_repo.list_assets(db, story_id, role="source")
            image_paths = [a.path for a in source_assets]
            output_dir = Path(settings.STORAGE_ROOT) / "outputs" / story_id

            if len(image_paths) < 2:
                raise RuntimeError(
                    "Cannot regenerate montage: need at least 2 source images"
                )

            image_path = await image_service.run_montage_pipeline(
                context_text=story.context_text,
                language=story.language,
                image_paths=image_paths,
                output_dir=output_dir,
            )

            await assets_repo.save_asset(
                db, story_id=story_id, role="output", path=image_path, mime_type="image/png"
            )
            await stories_repo.update_story(db, story_id, image_path=image_path)
            await jobs_repo.mark_succeeded(db, job_id, story_id=story_id)

    except Exception as exc:
        logger.exception(
            "regenerate_image failed",
            extra={"job_id": job_id, "story_id": story_id, "event": "regenerate_image.failure"},
        )
        async with session_maker() as db:
            from api_gateway.repositories import jobs_repo as jr
            await jr.mark_failed(db, job_id, str(exc))


async def regenerate_music(job_id: str, story_id: str | None, session_maker) -> None:
    from api_gateway.repositories import assets_repo, jobs_repo, stories_repo
    from api_gateway.services import recommender_service

    async with session_maker() as db:
        await jobs_repo.mark_running(db, job_id)

    try:
        async with session_maker() as db:
            from api_gateway.db import Story
            story = await db.get(Story, story_id)
            source_assets = await assets_repo.list_assets(db, story_id, role="source")
            image_paths = [a.path for a in source_assets]

            track_data = await recommender_service.recommend(
                db,
                context_text=story.context_text,
                image_paths=image_paths,
            )
            await stories_repo.update_story(db, story_id, track_data=track_data)
            await jobs_repo.mark_succeeded(db, job_id, story_id=story_id)

    except Exception as exc:
        logger.exception(
            "regenerate_music failed",
            extra={"job_id": job_id, "story_id": story_id, "event": "regenerate_music.failure"},
        )
        async with session_maker() as db:
            from api_gateway.repositories import jobs_repo as jr
            await jr.mark_failed(db, job_id, str(exc))
