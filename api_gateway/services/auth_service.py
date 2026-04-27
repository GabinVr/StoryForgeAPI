"""Spotify OAuth flow and session management."""
from __future__ import annotations

import datetime
import secrets
import time
from urllib.parse import urlencode

import httpx
from fastapi import HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from api_gateway.repositories import sessions_repo, users_repo
from api_gateway.settings import settings

_SPOTIFY_AUTH_URL = "https://accounts.spotify.com/authorize"
_SPOTIFY_TOKEN_URL = "https://accounts.spotify.com/api/token"
_SPOTIFY_ME_URL = "https://api.spotify.com/v1/me"
_SPOTIFY_TOP_TRACKS_URL = "https://api.spotify.com/v1/me/top/tracks"
_SCOPES = "user-top-read user-read-email user-read-private"

# In-memory OAuth state store — keyed by state string, TTL 5 minutes
_pending_states: dict[str, dict] = {}


def get_authorization_url(return_to: str | None) -> tuple[str, str]:
    """Return (authorization_url, state). Stores state for callback verification."""
    state = secrets.token_urlsafe(16)
    _pending_states[state] = {
        "return_to": return_to or "/",
        "expires_at": time.monotonic() + 300,
    }
    params = {
        "client_id": settings.SPOTIFY_CLIENT_ID,
        "response_type": "code",
        "redirect_uri": settings.SPOTIFY_REDIRECT_URI,
        "scope": _SCOPES,
        "state": state,
    }
    url = f"{_SPOTIFY_AUTH_URL}?{urlencode(params)}"
    return url, state


async def handle_callback(code: str, state: str, db: AsyncSession):
    """Exchange code for tokens, upsert user+connection, create session."""
    pending = _pending_states.pop(state, None)
    if pending is None or time.monotonic() > pending["expires_at"]:
        raise HTTPException(status_code=400, detail="Invalid or expired OAuth state")

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            token_resp = await client.post(
                _SPOTIFY_TOKEN_URL,
                data={
                    "grant_type": "authorization_code",
                    "code": code,
                    "redirect_uri": settings.SPOTIFY_REDIRECT_URI,
                },
                auth=(settings.SPOTIFY_CLIENT_ID, settings.SPOTIFY_CLIENT_SECRET),
            )
            if token_resp.status_code != 200:
                raise HTTPException(status_code=502, detail="Spotify token exchange failed")
            tokens = token_resp.json()

            me_resp = await client.get(
                _SPOTIFY_ME_URL,
                headers={"Authorization": f"Bearer {tokens['access_token']}"},
            )
            if me_resp.status_code != 200:
                raise HTTPException(status_code=502, detail="Spotify /me call failed")
            me = me_resp.json()
    except httpx.RequestError as exc:
        raise HTTPException(status_code=502, detail=f"Spotify unreachable: {exc.__class__.__name__}") from exc

    expires_at = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(
        seconds=tokens.get("expires_in", 3600)
    )

    images = me.get("images") or []
    avatar_url = images[0].get("url") if images else None

    user = await users_repo.get_or_create_user_by_spotify(
        db,
        spotify_user_id=me["id"],
        display_name=me.get("display_name"),
        email=me.get("email"),
        avatar_url=avatar_url,
        access_token=tokens["access_token"],
        refresh_token=tokens.get("refresh_token", ""),
        expires_at=expires_at,
        product=me.get("product"),
    )

    session = await sessions_repo.create_session(db, user.id)
    return_to = pending["return_to"]
    if return_to.startswith("/"):
        return_to = f"{settings.FRONTEND_BASE_URL}{return_to}"
    return session, return_to


async def refresh_token_if_needed(db: AsyncSession, user_id: str) -> str:
    """Return a valid access token, refreshing if within 5 minutes of expiry."""
    from api_gateway.repositories.users_repo import get_spotify_connection

    conn = await get_spotify_connection(db, user_id)
    if conn is None:
        raise HTTPException(status_code=403, detail="Spotify not connected")

    now = datetime.datetime.now(datetime.timezone.utc)
    if conn.expires_at > now + datetime.timedelta(minutes=5):
        return conn.access_token

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                _SPOTIFY_TOKEN_URL,
                data={"grant_type": "refresh_token", "refresh_token": conn.refresh_token},
                auth=(settings.SPOTIFY_CLIENT_ID, settings.SPOTIFY_CLIENT_SECRET),
            )
            if resp.status_code != 200:
                raise HTTPException(status_code=502, detail="Spotify token refresh failed")
            tokens = resp.json()
    except httpx.RequestError as exc:
        raise HTTPException(status_code=502, detail=f"Spotify unreachable: {exc.__class__.__name__}") from exc

    conn.access_token = tokens["access_token"]
    conn.expires_at = now + datetime.timedelta(seconds=tokens.get("expires_in", 3600))
    if "refresh_token" in tokens:
        conn.refresh_token = tokens["refresh_token"]
    conn.updated_at = now
    await db.commit()
    return conn.access_token
