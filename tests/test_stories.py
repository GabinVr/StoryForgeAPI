"""Tests for story creation, listing, detail, deletion, regeneration and 409 logic."""
from __future__ import annotations

import datetime
import io
from unittest.mock import patch

import pytest

from api_gateway.db import SpotifyConnection, Story, User, _now
from api_gateway.repositories import sessions_repo, stories_repo


async def _setup_user_with_session(db_session):
    user = User(display_name="Alice", email="alice@example.com", locale="fr", created_at=_now(), updated_at=_now())
    db_session.add(user)
    await db_session.flush()

    conn = SpotifyConnection(
        user_id=user.id,
        spotify_user_id="spotify_alice",
        display_name="Alice",
        product="premium",
        access_token="tok",
        refresh_token="ref",
        expires_at=_now() + datetime.timedelta(hours=1),
        updated_at=_now(),
    )
    db_session.add(conn)
    session = await sessions_repo.create_session(db_session, user.id)
    return user, session


def _fake_image():
    return ("images", ("test.jpg", b"fakepng", "image/jpeg"))


# ── POST /stories ──────────────────────────────────────────────────────────

async def test_create_story_returns_202(client, db_session):
    _, session = await _setup_user_with_session(db_session)
    with patch("api_gateway.workers.runner.enqueue"):
        response = await client.post(
            "/stories",
            data={"context": "Weekend trip", "language": "fr", "output_type": "montage"},
            files=[_fake_image()],
            cookies={"session": session.sid},
        )
    assert response.status_code == 202
    data = response.json()
    assert data["job_type"] == "create"
    assert data["status"] == "queued"
    assert data["story_id"] is not None


async def test_create_story_song_mode(client, db_session):
    _, session = await _setup_user_with_session(db_session)
    with patch("api_gateway.workers.runner.enqueue"):
        response = await client.post(
            "/stories",
            data={"context": "Chill evening", "language": "en", "output_type": "song"},
            files=[_fake_image()],
            cookies={"session": session.sid},
        )
    assert response.status_code == 202
    assert response.json()["job_type"] == "create"


async def test_create_story_requires_auth(client):
    response = await client.post(
        "/stories",
        data={"context": "test", "language": "fr"},
        files=[_fake_image()],
    )
    assert response.status_code == 401


async def test_create_story_requires_spotify(client, db_session):
    user = User(display_name="NoSpotify", email="ns@example.com", locale="fr", created_at=_now(), updated_at=_now())
    db_session.add(user)
    await db_session.flush()
    session = await sessions_repo.create_session(db_session, user.id)

    response = await client.post(
        "/stories",
        data={"context": "test", "language": "fr"},
        files=[_fake_image()],
        cookies={"session": session.sid},
    )
    assert response.status_code == 403


async def test_create_story_invalid_output_type(client, db_session):
    _, session = await _setup_user_with_session(db_session)
    response = await client.post(
        "/stories",
        data={"context": "test", "language": "fr", "output_type": "invalid"},
        files=[_fake_image()],
        cookies={"session": session.sid},
    )
    assert response.status_code == 422


# ── GET /stories ───────────────────────────────────────────────────────────

async def test_list_stories_empty(client, db_session):
    _, session = await _setup_user_with_session(db_session)
    response = await client.get("/stories", cookies={"session": session.sid})
    assert response.status_code == 200
    assert response.json() == []


async def test_list_stories_returns_own_stories(client, db_session):
    user, session = await _setup_user_with_session(db_session)
    story = await stories_repo.create_story(
        db_session, user_id=user.id, language="fr", context_text="A walk", output_type="montage"
    )
    response = await client.get("/stories", cookies={"session": session.sid})
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 1
    assert data[0]["id"] == story.id


# ── GET /stories/{id} ─────────────────────────────────────────────────────

async def test_get_story_detail(client, db_session):
    user, session = await _setup_user_with_session(db_session)
    story = await stories_repo.create_story(
        db_session, user_id=user.id, language="fr", context_text="Detail test", output_type="song"
    )
    response = await client.get(f"/stories/{story.id}", cookies={"session": session.sid})
    assert response.status_code == 200
    data = response.json()
    assert data["id"] == story.id
    assert data["status"] == "pending"


async def test_get_story_404_other_user(client, db_session):
    user, session = await _setup_user_with_session(db_session)

    other_user = User(display_name="Bob", email="bob@example.com", locale="fr", created_at=_now(), updated_at=_now())
    db_session.add(other_user)
    await db_session.flush()
    bob_conn = SpotifyConnection(
        user_id=other_user.id, spotify_user_id="spotify_bob", display_name="Bob", product="free",
        access_token="tok2", refresh_token="ref2", expires_at=_now() + datetime.timedelta(hours=1), updated_at=_now(),
    )
    db_session.add(bob_conn)
    await db_session.flush()
    bob_story = await stories_repo.create_story(
        db_session, user_id=other_user.id, language="en", context_text="Bob story", output_type="montage"
    )
    response = await client.get(f"/stories/{bob_story.id}", cookies={"session": session.sid})
    assert response.status_code == 404


# ── DELETE /stories/{id} ──────────────────────────────────────────────────

async def test_delete_story(client, db_session):
    user, session = await _setup_user_with_session(db_session)
    story = await stories_repo.create_story(
        db_session, user_id=user.id, language="fr", context_text="To delete", output_type="montage"
    )
    response = await client.delete(f"/stories/{story.id}", cookies={"session": session.sid})
    assert response.status_code == 204

    # Verify soft-deleted — GET returns 404
    response = await client.get(f"/stories/{story.id}", cookies={"session": session.sid})
    assert response.status_code == 404


# ── Regeneration 409 cases ─────────────────────────────────────────────────

async def test_regenerate_image_song_story_returns_409(client, db_session):
    user, session = await _setup_user_with_session(db_session)
    story = await stories_repo.create_story(
        db_session, user_id=user.id, language="fr", context_text="Song only", output_type="song"
    )
    response = await client.post(
        f"/stories/{story.id}/regenerate-image", cookies={"session": session.sid}
    )
    assert response.status_code == 409


async def test_regenerate_image_expired_sources_returns_409(client, db_session):
    user, session = await _setup_user_with_session(db_session)
    story = await stories_repo.create_story(
        db_session, user_id=user.id, language="fr", context_text="Expired", output_type="montage"
    )
    # Set retention in the past
    await stories_repo.update_story(
        db_session, story.id, source_retention_until=_now() - datetime.timedelta(hours=1)
    )
    response = await client.post(
        f"/stories/{story.id}/regenerate-image", cookies={"session": session.sid}
    )
    assert response.status_code == 409


async def test_create_story_returns_503_when_queue_full(client, db_session):
    from api_gateway.workers.runner import QueueFullError

    _, session = await _setup_user_with_session(db_session)
    with patch("api_gateway.services.story_service.enqueue", side_effect=QueueFullError("full")):
        response = await client.post(
            "/stories",
            data={"context": "test", "language": "fr", "output_type": "song"},
            files=[_fake_image()],
            cookies={"session": session.sid},
        )
    assert response.status_code == 503


async def test_regenerate_music_creates_job(client, db_session):
    user, session = await _setup_user_with_session(db_session)
    story = await stories_repo.create_story(
        db_session, user_id=user.id, language="fr", context_text="Regen music", output_type="montage"
    )
    with patch("api_gateway.workers.runner.enqueue"):
        response = await client.post(
            f"/stories/{story.id}/regenerate-music", cookies={"session": session.sid}
        )
    assert response.status_code == 202
    assert response.json()["job_type"] == "regenerate_music"
