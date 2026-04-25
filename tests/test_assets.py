"""Tests for asset-serving endpoints: /stories/{id}/image and /stories/{id}/download."""
from __future__ import annotations

import datetime
import tempfile
from pathlib import Path

import pytest

from api_gateway.db import SpotifyConnection, User, _now
from api_gateway.repositories import sessions_repo, stories_repo


async def _setup(db_session):
    user = User(display_name="Asset", email="asset@test.com", locale="fr", created_at=_now(), updated_at=_now())
    db_session.add(user)
    await db_session.flush()
    db_session.add(SpotifyConnection(
        user_id=user.id, spotify_user_id="spot_asset", display_name="Asset", product="premium",
        access_token="tok", refresh_token="ref",
        expires_at=_now() + datetime.timedelta(hours=1), updated_at=_now(),
    ))
    session = await sessions_repo.create_session(db_session, user.id)
    story = await stories_repo.create_story(
        db_session, user_id=user.id, language="fr", context_text="asset test", output_type="montage"
    )
    return user, session, story


# ── /image ────────────────────────────────────────────────────────────────────

async def test_get_image_no_image_path_returns_404(client, db_session):
    _, session, story = await _setup(db_session)
    response = await client.get(f"/stories/{story.id}/image", cookies={"session": session.sid})
    assert response.status_code == 404


async def test_get_image_missing_file_returns_404(client, db_session):
    _, session, story = await _setup(db_session)
    await stories_repo.update_story(db_session, story.id, image_path="/nonexistent/path/final.png")
    response = await client.get(f"/stories/{story.id}/image", cookies={"session": session.sid})
    assert response.status_code == 404


async def test_get_image_serves_file(client, db_session):
    _, session, story = await _setup(db_session)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        f.write(b"\x89PNG fake image bytes")
        tmp_path = f.name

    await stories_repo.update_story(db_session, story.id, image_path=tmp_path)
    response = await client.get(f"/stories/{story.id}/image", cookies={"session": session.sid})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/png")


async def test_get_image_requires_auth(client, db_session):
    _, _, story = await _setup(db_session)
    response = await client.get(f"/stories/{story.id}/image")
    assert response.status_code == 401


# ── /download ─────────────────────────────────────────────────────────────────

async def test_download_returns_attachment_header(client, db_session):
    _, session, story = await _setup(db_session)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        f.write(b"\x89PNG fake image bytes")
        tmp_path = f.name

    await stories_repo.update_story(db_session, story.id, image_path=tmp_path)
    response = await client.get(f"/stories/{story.id}/download", cookies={"session": session.sid})
    assert response.status_code == 200
    assert "attachment" in response.headers.get("content-disposition", "")
    assert story.id in response.headers.get("content-disposition", "")


async def test_download_no_image_returns_404(client, db_session):
    _, session, story = await _setup(db_session)
    response = await client.get(f"/stories/{story.id}/download", cookies={"session": session.sid})
    assert response.status_code == 404
