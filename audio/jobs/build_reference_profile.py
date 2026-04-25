"""CLI: populate reference_profile_tracks from your Spotify top tracks.

Usage:
    python -m audio.jobs.build_reference_profile --limit 50

Requires SPOTIFY_CLIENT_ID, SPOTIFY_CLIENT_SECRET, GOOGLE_API_KEY in .env.
Also requires DATABASE_URL pointing to a running Postgres instance.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

# Allow importing audio.api.* from project root
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def _normalize_key(title: str, artist: str) -> str:
    t = " ".join(title.strip().casefold().split())
    a = " ".join(artist.strip().casefold().split())
    return f"{a}::{t}"


async def _fetch_user_top_tracks(session_maker, limit: int, user_email: str | None) -> list[dict]:
    """Pull the logged-in user's top tracks via OAuth. Requires a prior /auth/spotify/login."""
    import spotipy

    from api_gateway.repositories.users_repo import (
        get_first_user,
        get_user_by_email,
    )
    from api_gateway.services.auth_service import refresh_token_if_needed

    async with session_maker() as db:
        user = (
            await get_user_by_email(db, user_email)
            if user_email
            else await get_first_user(db)
        )
        if user is None:
            target = f"email={user_email}" if user_email else "any"
            raise RuntimeError(
                f"No user found ({target}). Log in first via /auth/spotify/login, then rerun."
            )
        access_token = await refresh_token_if_needed(db, user.id)

    sp = spotipy.Spotify(auth=access_token)
    # Spotify caps /me/top/tracks at 50 per page — paginate if caller asks for more.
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


async def run(limit: int, user_email: str | None) -> None:
    from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession

    from api_gateway.db import Base, TrackCatalog, ReferenceProfileTrack, _now
    from api_gateway.settings import settings

    engine = create_async_engine(settings.DATABASE_URL)
    session_maker = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    from audio.jobs.weekly_update import (
        GoogleAudioFeatureExtractor,
        ITunesPreviewProvider,
        _normalize_key as _nk,
    )
    from audio.api.google_embeddings import GoogleEmbeddingsClient
    from audio.api.itunes import iTunesClient
    from audio.api.chromadb_client import ChromaDBClient

    items = await _fetch_user_top_tracks(session_maker, limit, user_email)
    logger.info("Fetched %d top tracks from Spotify", len(items))

    feature_extractor = GoogleAudioFeatureExtractor(GoogleEmbeddingsClient())
    preview_provider = ITunesPreviewProvider(iTunesClient())
    chroma = ChromaDBClient()

    processed = 0
    async with session_maker() as db:
        for rank, item in enumerate(items):
            title = str(item.get("name", "")).strip()
            artists = item.get("artists") or [{}]
            artist = str(artists[0].get("name", "")).strip()
            if not title or not artist:
                continue

            track_key = _nk(title, artist)
            weight = round(1.0 - rank / limit, 4)

            spotify_id = item.get("id")
            external_url = item.get("external_urls", {}).get("spotify")
            album_art = (item.get("album", {}).get("images") or [{}])[0].get("url")

            # Upsert into tracks_catalog
            existing = await db.get(TrackCatalog, track_key)
            now = _now()
            if existing is None:
                db.add(TrackCatalog(
                    track_key=track_key, title=title, artist=artist,
                    source_first_seen="spotify", spotify_track_id=spotify_id,
                    external_url=external_url,
                    embed_url=f"https://open.spotify.com/embed/track/{spotify_id}" if spotify_id else None,
                    album_art_url=album_art, last_seen_at=now,
                ))
            else:
                existing.last_seen_at = now
                if spotify_id and not existing.spotify_track_id:
                    existing.spotify_track_id = spotify_id

            # Upsert embedding into Chroma if not already there
            if not chroma.has(track_key):
                preview_path = preview_provider.download_preview(title, artist)
                if preview_path:
                    try:
                        features = feature_extractor.extract(preview_path)
                        if features:
                            from audio.jobs.weekly_update import ProcessedTrack
                            chroma.save(ProcessedTrack(
                                key=track_key, title=title, artist=artist,
                                source="spotify", features=features,
                            ))
                            logger.info("Embedded %s", track_key)
                    finally:
                        try:
                            preview_path.unlink(missing_ok=True)
                        except OSError:
                            pass
            else:
                logger.info("Cache hit: %s", track_key)

            # Upsert into reference_profile_tracks
            ref = await db.get(ReferenceProfileTrack, track_key)
            if ref is None:
                db.add(ReferenceProfileTrack(track_key=track_key, weight=weight, updated_at=now))
            else:
                ref.weight = weight
                ref.updated_at = now

            await db.commit()
            processed += 1

    logger.info("Reference profile built: %d tracks", processed)
    await engine.dispose()


def main():
    parser = argparse.ArgumentParser(description="Build reference music profile from your Spotify top tracks")
    parser.add_argument("--limit", type=int, default=int(os.getenv("REFERENCE_PROFILE_LIMIT", "50")))
    parser.add_argument(
        "--user-email",
        type=str,
        default=os.getenv("REFERENCE_PROFILE_USER_EMAIL"),
        help="Email of the logged-in user whose top tracks seed the reference profile. "
             "Omit to pick the first user in the DB (single-tenant MVP default).",
    )
    args = parser.parse_args()
    asyncio.run(run(args.limit, args.user_email))


if __name__ == "__main__":
    main()
