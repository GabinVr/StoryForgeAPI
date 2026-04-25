"""Tests for worker task dispatch, error capture, and output_type routing."""
from __future__ import annotations

import asyncio
import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from api_gateway.db import SpotifyConnection, Story, User, _now
from api_gateway.repositories import assets_repo, jobs_repo, sessions_repo, stories_repo


async def _make_story(db_session, output_type="montage") -> tuple[User, Story]:
    user = User(display_name="Worker", email="w@x.com", locale="fr", created_at=_now(), updated_at=_now())
    db_session.add(user)
    await db_session.flush()
    conn = SpotifyConnection(
        user_id=user.id, spotify_user_id="spot_w", display_name="W", product="free",
        access_token="tok", refresh_token="ref",
        expires_at=_now() + datetime.timedelta(hours=1), updated_at=_now(),
    )
    db_session.add(conn)
    story = await stories_repo.create_story(
        db_session, user_id=user.id, language="fr", context_text="test context", output_type=output_type
    )
    return user, story


def _make_session_maker(db_session):
    """Return a fake session_maker that yields the test db_session."""
    class FakeCtx:
        async def __aenter__(self):
            return db_session
        async def __aexit__(self, *args):
            await db_session.commit()

    class FakeMaker:
        def __call__(self):
            return FakeCtx()

    return FakeMaker()


# ── create_story montage mode ─────────────────────────────────────────────

async def test_create_story_montage_succeeds(db_session):
    user, story = await _make_story(db_session, output_type="montage")
    # montage requires >= 2 source images; add two so the pipeline branch triggers
    await assets_repo.save_asset(db_session, story_id=story.id, role="source", path="/tmp/a.jpg", mime_type="image/jpeg")
    await assets_repo.save_asset(db_session, story_id=story.id, role="source", path="/tmp/b.jpg", mime_type="image/jpeg")
    job = await jobs_repo.create_job(db_session, user_id=user.id, story_id=story.id, job_type="create")

    mock_track = {"id": "spot_t", "name": "T", "artist": "A", "external_url": "u", "embed_url": "e", "album_art_url": "a"}

    with patch("api_gateway.services.image_service.run_montage_pipeline", new=AsyncMock(return_value="/storage/outputs/x/final.png")) as mock_img, \
         patch("api_gateway.services.recommender_service.recommend", new=AsyncMock(return_value=mock_track)):

        from api_gateway.workers.tasks import create_story
        await create_story(job_id=job.id, story_id=story.id, session_maker=_make_session_maker(db_session))

    mock_img.assert_called_once()
    updated_job = await jobs_repo.get_job(db_session, job.id, user.id)
    assert updated_job.status == "succeeded"
    updated_story = await db_session.get(Story, story.id)
    assert updated_story.status == "ready"
    assert updated_story.track_data == mock_track


# ── montage fallback: single image must skip montage, go song-only ────────

async def test_create_story_montage_with_single_image_falls_back_to_song(db_session):
    user, story = await _make_story(db_session, output_type="montage")
    # Only ONE source image — montage pipeline must be skipped
    await assets_repo.save_asset(db_session, story_id=story.id, role="source", path="/tmp/only.jpg", mime_type="image/jpeg")
    job = await jobs_repo.create_job(db_session, user_id=user.id, story_id=story.id, job_type="create")

    mock_track = {"id": "spot_solo", "name": "Solo", "artist": "X", "external_url": "u", "embed_url": "e", "album_art_url": "a"}

    with patch("api_gateway.services.image_service.run_montage_pipeline", new=AsyncMock()) as mock_img, \
         patch("api_gateway.services.recommender_service.recommend", new=AsyncMock(return_value=mock_track)):

        from api_gateway.workers.tasks import create_story
        await create_story(job_id=job.id, story_id=story.id, session_maker=_make_session_maker(db_session))

    mock_img.assert_not_called()
    updated_job = await jobs_repo.get_job(db_session, job.id, user.id)
    assert updated_job.status == "succeeded"
    updated_story = await db_session.get(Story, story.id)
    assert updated_story.status == "ready"
    assert updated_story.image_path is None
    assert updated_story.track_data == mock_track


# ── create_story song mode ────────────────────────────────────────────────

async def test_create_story_song_mode_skips_image_pipeline(db_session):
    user, story = await _make_story(db_session, output_type="song")
    job = await jobs_repo.create_job(db_session, user_id=user.id, story_id=story.id, job_type="create")

    mock_track = {"id": "spot_s", "name": "S", "artist": "B", "external_url": "u", "embed_url": "e", "album_art_url": "a"}

    with patch("api_gateway.services.image_service.run_montage_pipeline", new=AsyncMock()) as mock_img, \
         patch("api_gateway.services.recommender_service.recommend", new=AsyncMock(return_value=mock_track)):

        from api_gateway.workers.tasks import create_story
        await create_story(job_id=job.id, story_id=story.id, session_maker=_make_session_maker(db_session))

    mock_img.assert_not_called()
    updated_story = await db_session.get(Story, story.id)
    assert updated_story.image_path is None
    assert updated_story.status == "ready"


# ── error capture ─────────────────────────────────────────────────────────

async def test_create_story_captures_exception_as_failed(db_session):
    user, story = await _make_story(db_session, output_type="song")
    job = await jobs_repo.create_job(db_session, user_id=user.id, story_id=story.id, job_type="create")

    with patch("api_gateway.services.recommender_service.recommend", new=AsyncMock(side_effect=RuntimeError("Gemini timeout"))):
        from api_gateway.workers.tasks import create_story
        await create_story(job_id=job.id, story_id=story.id, session_maker=_make_session_maker(db_session))

    updated_job = await jobs_repo.get_job(db_session, job.id, user.id)
    assert updated_job.status == "failed"
    assert "Gemini timeout" in updated_job.error_message

    updated_story = await db_session.get(Story, story.id)
    assert updated_story.status == "failed"
