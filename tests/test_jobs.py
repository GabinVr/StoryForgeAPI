"""Tests for job status polling and crash recovery."""
from __future__ import annotations

import datetime

from api_gateway.db import Job, Session, SpotifyConnection, User, _now
from api_gateway.repositories import jobs_repo, sessions_repo
from api_gateway.workers.runner import recover_running_jobs


async def _make_user_and_session(db_session):
    user = User(display_name="Eve", email="eve@example.com", locale="fr", created_at=_now(), updated_at=_now())
    db_session.add(user)
    await db_session.flush()
    session = await sessions_repo.create_session(db_session, user.id)
    return user, session


# ── GET /jobs/{id} ────────────────────────────────────────────────────────

async def test_get_job_returns_status(client, db_session):
    user, session = await _make_user_and_session(db_session)
    job = await jobs_repo.create_job(db_session, user_id=user.id, story_id=None, job_type="create")

    response = await client.get(f"/jobs/{job.id}", cookies={"session": session.sid})
    assert response.status_code == 200
    data = response.json()
    assert data["id"] == job.id
    assert data["status"] == "queued"
    assert data["job_type"] == "create"


async def test_get_job_404_other_user(client, db_session):
    user, session = await _make_user_and_session(db_session)

    other = User(display_name="Mallory", email="m@example.com", locale="fr", created_at=_now(), updated_at=_now())
    db_session.add(other)
    await db_session.flush()
    other_job = await jobs_repo.create_job(db_session, user_id=other.id, story_id=None, job_type="create")

    response = await client.get(f"/jobs/{other_job.id}", cookies={"session": session.sid})
    assert response.status_code == 404


async def test_get_job_401_unauthenticated(client, db_session):
    user, _ = await _make_user_and_session(db_session)
    job = await jobs_repo.create_job(db_session, user_id=user.id, story_id=None, job_type="create")
    response = await client.get(f"/jobs/{job.id}")
    assert response.status_code == 401


# ── Job transitions ───────────────────────────────────────────────────────

async def test_job_mark_running(db_session):
    user = User(display_name="X", email="x@x.com", locale="fr", created_at=_now(), updated_at=_now())
    db_session.add(user)
    await db_session.flush()
    job = await jobs_repo.create_job(db_session, user_id=user.id, story_id=None, job_type="create")

    await jobs_repo.mark_running(db_session, job.id)
    updated = await jobs_repo.get_job(db_session, job.id, user.id)
    assert updated.status == "running"
    assert updated.started_at is not None


async def test_job_mark_succeeded(db_session):
    user = User(display_name="X", email="x2@x.com", locale="fr", created_at=_now(), updated_at=_now())
    db_session.add(user)
    await db_session.flush()
    job = await jobs_repo.create_job(db_session, user_id=user.id, story_id=None, job_type="create")

    await jobs_repo.mark_succeeded(db_session, job.id, story_id="story_xyz")
    updated = await jobs_repo.get_job(db_session, job.id, user.id)
    assert updated.status == "succeeded"
    assert updated.story_id == "story_xyz"
    assert updated.finished_at is not None


async def test_job_mark_failed(db_session):
    user = User(display_name="X", email="x3@x.com", locale="fr", created_at=_now(), updated_at=_now())
    db_session.add(user)
    await db_session.flush()
    job = await jobs_repo.create_job(db_session, user_id=user.id, story_id=None, job_type="create")

    await jobs_repo.mark_failed(db_session, job.id, "Something went wrong")
    updated = await jobs_repo.get_job(db_session, job.id, user.id)
    assert updated.status == "failed"
    assert "Something went wrong" in updated.error_message


# ── Crash recovery ────────────────────────────────────────────────────────

async def test_recover_running_jobs_marks_failed(db_session):
    user = User(display_name="Crash", email="crash@x.com", locale="fr", created_at=_now(), updated_at=_now())
    db_session.add(user)
    await db_session.flush()

    job = await jobs_repo.create_job(db_session, user_id=user.id, story_id=None, job_type="create")
    await jobs_repo.mark_running(db_session, job.id)

    from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
    # Use same DB session maker from the fixture
    from api_gateway.db import create_session_maker as _csm, create_engine as _ce

    # Patch session_maker to use our test db_session's engine
    from sqlalchemy.ext.asyncio import async_sessionmaker as asm
    mock_maker = db_session.get_bind().__class__  # just use db_session directly

    # Directly call recover via the db_session we already have
    from api_gateway.workers.runner import recover_running_jobs
    from unittest.mock import AsyncMock, MagicMock

    async def fake_session_maker_cm():
        return db_session

    class FakeMaker:
        def __call__(self):
            return db_session

        def __enter__(self):
            return db_session

        async def __aenter__(self):
            return db_session

        async def __aexit__(self, *args):
            pass

    class FakeCtx:
        async def __aenter__(self):
            return db_session
        async def __aexit__(self, *args):
            await db_session.commit()

    class SM:
        def __call__(self):
            return FakeCtx()

    await recover_running_jobs(SM())

    updated = await jobs_repo.get_job(db_session, job.id, user.id)
    assert updated.status == "failed"
    assert "restarted" in updated.error_message.lower()
