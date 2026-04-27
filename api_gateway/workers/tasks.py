"""Worker task implementations."""
from __future__ import annotations

import asyncio
import logging
import shutil
from pathlib import Path

from api_gateway.settings import settings

logger = logging.getLogger(__name__)


def _passthrough_single_image(source_path: str, output_dir: Path) -> str:
    """Copy a single source image into the output dir as final.<ext>.

    Used when output_type=montage but only one source image was provided —
    no compositing is necessary, so we reuse the input as the output asset.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(source_path).suffix or ".png"
    dest = output_dir / f"final{suffix}"
    shutil.copy(source_path, dest)
    return str(dest)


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
            elif story.output_type == "montage" and len(image_paths) == 1:
                # Single-image montage: nothing to composite — reuse the input image
                # as the output and still run the music recommender.
                logger.info(
                    "Single-image montage — reusing source image as output",
                    extra={
                        "story_id": story_id,
                        "event": "create_story.single_image_passthrough",
                    },
                )
                image_path = _passthrough_single_image(image_paths[0], output_dir)
                track_data = await recommender_service.recommend(
                    db,
                    context_text=story.context_text,
                    image_paths=image_paths,
                )
            else:
                # song-only: output_type=song OR montage with no images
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

            if not image_paths:
                raise RuntimeError(
                    "Cannot regenerate image: no source images available"
                )

            if len(image_paths) == 1:
                # Single-image: nothing to recompose — passthrough the source.
                image_path = _passthrough_single_image(image_paths[0], output_dir)
            else:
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
