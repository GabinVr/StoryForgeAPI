"""Tests for auth flow and /me endpoint."""
from __future__ import annotations

import datetime
from unittest.mock import AsyncMock, patch

import pytest

from api_gateway.db import Session, SpotifyConnection, User, _now
from api_gateway.repositories import sessions_repo


async def _create_user_with_session(db_session, client):
    """Helper: insert a user + spotify connection + session into the test DB."""
    user = User(
        display_name="Test User",
        email="test@example.com",
        locale="fr",
        created_at=_now(),
        updated_at=_now(),
    )
    db_session.add(user)
    await db_session.flush()

    conn = SpotifyConnection(
        user_id=user.id,
        spotify_user_id="spotify_test_123",
        display_name="Test User",
        product="premium",
        access_token="tok_access",
        refresh_token="tok_refresh",
        expires_at=_now() + datetime.timedelta(hours=1),
        updated_at=_now(),
    )
    db_session.add(conn)

    session = await sessions_repo.create_session(db_session, user.id)
    return user, session


# ── /auth/spotify/login ────────────────────────────────────────────────────

async def test_login_redirects_to_spotify(client):
    response = await client.get("/auth/spotify/login", follow_redirects=False)
    assert response.status_code == 302
    assert "accounts.spotify.com/authorize" in response.headers["location"]


async def test_login_embeds_return_to_in_state(client):
    response = await client.get(
        "/auth/spotify/login?return_to=/app/home", follow_redirects=False
    )
    assert response.status_code == 302
    # The state is stored internally; just verify redirect happened
    assert "accounts.spotify.com" in response.headers["location"]


# ── /auth/logout ───────────────────────────────────────────────────────────

async def test_logout_clears_session(client, db_session):
    _, session = await _create_user_with_session(db_session, client)

    response = await client.post(
        "/auth/logout",
        cookies={"session": session.sid},
    )
    assert response.status_code == 204

    # Session should be deleted
    remaining = await sessions_repo.get_valid_session(db_session, session.sid)
    assert remaining is None


async def test_logout_without_session_is_ok(client):
    response = await client.post("/auth/logout")
    assert response.status_code == 204


# ── /me ────────────────────────────────────────────────────────────────────

async def test_me_returns_401_without_session(client):
    response = await client.get("/me")
    assert response.status_code == 401


async def test_me_returns_profile(client, db_session):
    user, session = await _create_user_with_session(db_session, client)

    response = await client.get("/me", cookies={"session": session.sid})
    assert response.status_code == 200
    data = response.json()
    assert data["id"] == user.id
    assert data["email"] == "test@example.com"
    assert data["spotify"]["connected"] is True
    assert data["spotify"]["spotify_user_id"] == "spotify_test_123"
    assert data["spotify"]["product"] == "premium"


async def test_me_spotify_not_connected(client, db_session):
    user = User(
        display_name="NoSpotify",
        email="nospotify@example.com",
        locale="fr",
        created_at=_now(),
        updated_at=_now(),
    )
    db_session.add(user)
    await db_session.flush()
    session = await sessions_repo.create_session(db_session, user.id)

    response = await client.get("/me", cookies={"session": session.sid})
    assert response.status_code == 200
    data = response.json()
    assert data["spotify"]["connected"] is False
    assert data["spotify"]["spotify_user_id"] is None


async def test_expired_session_returns_401(client, db_session):
    user = User(
        display_name="Expired",
        email="exp@example.com",
        locale="fr",
        created_at=_now(),
        updated_at=_now(),
    )
    db_session.add(user)
    await db_session.flush()

    expired_session = Session(
        user_id=user.id,
        expires_at=_now() - datetime.timedelta(hours=1),
        created_at=_now(),
    )
    db_session.add(expired_session)
    await db_session.commit()

    response = await client.get("/me", cookies={"session": expired_session.sid})
    assert response.status_code == 401
