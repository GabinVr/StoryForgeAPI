"""Build the user's reference taste profile from their Spotify top tracks.

Called as a FastAPI BackgroundTask immediately after a successful Spotify OAuth
sign-in.  The function is idempotent: it exits early when
``reference_profile_tracks`` already contains rows.

**Important — no heavy I/O in this task.**
Gemini embedding and iTunes preview downloads are long-running operations that
would compete with the web server's own Gemini calls (story recommendation).
This task therefore only writes lightweight metadata to Postgres:
  - TrackCatalog  (spotify IDs, URLs, album art)
  - ReferenceProfileTrack  (track_key + weight from top-track rank)

ChromaDB audio embeddings for these tracks are produced separately by the
``seeder`` docker-compose service (``audio.jobs.weekly_update``), which runs
in its own container and therefore cannot starve the web server's event loop.
"""
from __future__ import annotations

import asyncio
import functools
import logging

logger = logging.getLogger(__name__)


def _normalize_key(title: str, artist: str) -> str:
    t = " ".join(title.strip().casefold().split())
    a = " ".join(artist.strip().casefold().split())
    return f"{a}::{t}"


async def build_taste_profile_if_empty(user_id: str, session_maker) -> None:
    """Populate ``reference_profile_tracks`` from the user's Spotify top tracks.

    Only runs when the table is empty (first sign-in / cold start).  All errors
    are caught so a failure never propagates to the HTTP response.

    Args:
        user_id:        The ID of the user who just signed in.
        session_maker:  AsyncSessionMaker factory (``request.app.state.session_maker``).
    """
    from api_gateway.db import ReferenceProfileTrack, TrackCatalog, _now
    from api_gateway.repositories import tracks_repo
    from api_gateway.services.auth_service import refresh_token_if_needed
    from api_gateway.settings import settings

    # ------------------------------------------------------------------ #
    # 1. Check whether the profile is already populated                   #
    # ------------------------------------------------------------------ #
    try:
        async with session_maker() as db:
            existing = await tracks_repo.get_reference_profile(db)
            if existing:
                logger.info(
                    "Reference profile already has %d tracks — skipping taste build",
                    len(existing),
                )
                return
    except Exception as exc:
        logger.warning("Could not check reference profile: %s", exc)
        return

    # ------------------------------------------------------------------ #
    # 2. Get a valid Spotify access token for this user                   #
    # ------------------------------------------------------------------ #
    try:
        async with session_maker() as db:
            access_token = await refresh_token_if_needed(db, user_id)
    except Exception as exc:
        logger.warning("Cannot get Spotify token for taste profile (user=%s): %s", user_id, exc)
        return

    # ------------------------------------------------------------------ #
    # 3. Fetch user's top tracks (spotipy is synchronous → thread pool)  #
    # ------------------------------------------------------------------ #
    limit = settings.REFERENCE_PROFILE_LIMIT

    def _fetch_top_tracks(token: str) -> list[dict]:
        import spotipy
        sp = spotipy.Spotify(auth=token)
        items: list[dict] = []
        fetched = 0
        while fetched < limit:
            page_size = min(50, limit - fetched)
            page = sp.current_user_top_tracks(
                limit=page_size, offset=fetched, time_range="medium_term"
            )
            batch = page.get("items") or []
            if not batch:
                break
            items.extend(batch)
            fetched += len(batch)
        return items

    try:
        items = await asyncio.get_event_loop().run_in_executor(
            None, functools.partial(_fetch_top_tracks, access_token)
        )
    except Exception as exc:
        logger.warning("Failed to fetch Spotify top tracks for user=%s: %s", user_id, exc)
        return

    if not items:
        logger.warning("No top tracks returned for user=%s — taste profile skipped", user_id)
        return

    logger.info("Fetched %d top tracks for taste profile (user=%s)", len(items), user_id)

    # ------------------------------------------------------------------ #
    # 4. Persist metadata to Postgres (no Gemini / no iTunes downloads)  #
    # ------------------------------------------------------------------ #
    track_count = len(items)
    processed = 0

    async with session_maker() as db:
        for rank, item in enumerate(items):
            title = str(item.get("name", "")).strip()
            artists_raw = item.get("artists") or [{}]
            artist = str(artists_raw[0].get("name", "")).strip()
            if not title or not artist:
                continue

            track_key = _normalize_key(title, artist)
            weight = round(1.0 - rank / track_count, 4)
            spotify_id = item.get("id")
            external_url = (item.get("external_urls") or {}).get("spotify")
            album_images = (item.get("album") or {}).get("images") or []
            album_art = album_images[0].get("url") if album_images else None
            now = _now()

            # -- TrackCatalog upsert (metadata only) --
            try:
                existing_tc = await db.get(TrackCatalog, track_key)
                if existing_tc is None:
                    db.add(TrackCatalog(
                        track_key=track_key,
                        title=title,
                        artist=artist,
                        source_first_seen="spotify_profile",
                        spotify_track_id=spotify_id,
                        external_url=external_url,
                        embed_url=(
                            f"https://open.spotify.com/embed/track/{spotify_id}"
                            if spotify_id else None
                        ),
                        album_art_url=album_art,
                        last_seen_at=now,
                    ))
                else:
                    existing_tc.last_seen_at = now
                    if spotify_id and not existing_tc.spotify_track_id:
                        existing_tc.spotify_track_id = spotify_id
            except Exception as exc:
                logger.warning("TrackCatalog upsert failed for %s: %s", track_key, exc)
                continue

            # -- ReferenceProfileTrack upsert --
            try:
                ref = await db.get(ReferenceProfileTrack, track_key)
                if ref is None:
                    db.add(ReferenceProfileTrack(
                        track_key=track_key, weight=weight, updated_at=now
                    ))
                else:
                    ref.weight = weight
                    ref.updated_at = now
                await db.commit()
                processed += 1
            except Exception as exc:
                logger.warning("ReferenceProfileTrack upsert failed for %s: %s", track_key, exc)

    logger.info(
        "Taste profile build complete: %d/%d tracks saved to Postgres (user=%s)",
        processed, track_count, user_id,
    )
