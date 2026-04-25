from __future__ import annotations

import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api_gateway.db import ReferenceProfileTrack, TrackCatalog, _now


async def upsert_track(
    db: AsyncSession,
    *,
    track_key: str,
    title: str,
    artist: str,
    source_first_seen: str,
    spotify_track_id: str | None = None,
    external_url: str | None = None,
    embed_url: str | None = None,
    album_art_url: str | None = None,
) -> TrackCatalog:
    existing = await db.get(TrackCatalog, track_key)
    now = _now()
    if existing is None:
        track = TrackCatalog(
            track_key=track_key,
            title=title,
            artist=artist,
            source_first_seen=source_first_seen,
            spotify_track_id=spotify_track_id,
            external_url=external_url,
            embed_url=embed_url,
            album_art_url=album_art_url,
            last_seen_at=now,
        )
        db.add(track)
    else:
        existing.last_seen_at = now
        if spotify_track_id:
            existing.spotify_track_id = spotify_track_id
        if external_url:
            existing.external_url = external_url
        if embed_url:
            existing.embed_url = embed_url
        if album_art_url:
            existing.album_art_url = album_art_url
        track = existing
    await db.commit()
    await db.refresh(track)
    return track


async def get_tracks_with_spotify_ids(
    db: AsyncSession, track_keys: list[str]
) -> list[TrackCatalog]:
    if not track_keys:
        return []
    result = await db.execute(
        select(TrackCatalog).where(
            TrackCatalog.track_key.in_(track_keys),
            TrackCatalog.spotify_track_id.isnot(None),
        )
    )
    return list(result.scalars().all())


async def get_reference_profile(db: AsyncSession) -> list[ReferenceProfileTrack]:
    result = await db.execute(select(ReferenceProfileTrack))
    return list(result.scalars().all())


async def upsert_reference_track(
    db: AsyncSession, track_key: str, weight: float
) -> None:
    existing = await db.get(ReferenceProfileTrack, track_key)
    now = _now()
    if existing is None:
        db.add(ReferenceProfileTrack(track_key=track_key, weight=weight, updated_at=now))
    else:
        existing.weight = weight
        existing.updated_at = now
    await db.commit()
