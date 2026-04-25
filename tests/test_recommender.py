"""Tests for the recommender service — all external I/O mocked."""
from __future__ import annotations

import math
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from api_gateway.services.recommender_service import (
    _normalize_vector,
    _weighted_mean,
)


# ── Pure math helpers ──────────────────────────────────────────────────────

def test_normalize_vector_unit_vector():
    v = [3.0, 4.0]
    n = _normalize_vector(v)
    assert abs(math.sqrt(n[0] ** 2 + n[1] ** 2) - 1.0) < 1e-9


def test_normalize_zero_vector_returns_as_is():
    v = [0.0, 0.0]
    assert _normalize_vector(v) == [0.0, 0.0]


def test_weighted_mean_equal_weights():
    v1 = [1.0, 0.0]
    v2 = [0.0, 1.0]
    result = _weighted_mean([v1, v2], [1.0, 1.0])
    assert abs(result[0] - 0.5) < 1e-9
    assert abs(result[1] - 0.5) < 1e-9


def test_weighted_mean_skewed_weights():
    v1 = [1.0, 0.0]
    v2 = [0.0, 1.0]
    result = _weighted_mean([v1, v2], [3.0, 1.0])
    assert abs(result[0] - 0.75) < 1e-9
    assert abs(result[1] - 0.25) < 1e-9


def test_weighted_mean_empty_returns_empty():
    assert _weighted_mean([], []) == []


# ── recommend() with mocked I/O ────────────────────────────────────────────

async def test_recommend_returns_spotify_track(db_session):
    from api_gateway.db import ReferenceProfileTrack, TrackCatalog, _now
    from api_gateway.repositories.tracks_repo import upsert_track

    # Insert a track with spotify_track_id
    await upsert_track(
        db_session,
        track_key="radiohead::creep",
        title="Creep",
        artist="Radiohead",
        source_first_seen="spotify",
        spotify_track_id="spotify_creep_123",
        external_url="https://open.spotify.com/track/spotify_creep_123",
        embed_url="https://open.spotify.com/embed/track/spotify_creep_123",
        album_art_url="https://example.com/art.jpg",
    )
    # Insert reference profile track
    db_session.add(ReferenceProfileTrack(track_key="radiohead::creep", weight=0.9, updated_at=_now()))
    await db_session.commit()

    mock_embedding = [0.1] * 768
    mock_chroma_candidates = [{"key": "radiohead::creep", "distance": 0.1, "title": "Creep", "artist": "Radiohead", "source": "spotify"}]

    with patch("audio.api.chromadb_client.ChromaDBClient.__init__", return_value=None), \
         patch("api_gateway.services.recommender_service._build_context_embedding", new=AsyncMock(return_value=mock_embedding)), \
         patch("audio.api.chromadb_client.ChromaDBClient.get_track", return_value={"features": mock_embedding}), \
         patch("audio.api.chromadb_client.ChromaDBClient.query_by_embedding", return_value=mock_chroma_candidates):

        from api_gateway.services.recommender_service import recommend
        result = await recommend(db_session, context_text="Sad day", image_paths=[])

    assert result is not None
    assert result["id"] == "spotify_creep_123"
    assert result["name"] == "Creep"
    assert result["artist"] == "Radiohead"


async def test_recommend_returns_none_when_no_candidates(db_session):
    with patch("audio.api.chromadb_client.ChromaDBClient.__init__", return_value=None), \
         patch("api_gateway.services.recommender_service._build_context_embedding", new=AsyncMock(return_value=[0.1] * 768)), \
         patch("audio.api.chromadb_client.ChromaDBClient.get_track", return_value=None), \
         patch("audio.api.chromadb_client.ChromaDBClient.query_by_embedding", return_value=[]):

        from api_gateway.services.recommender_service import recommend
        result = await recommend(db_session, context_text="No results", image_paths=[])

    assert result is None


async def test_recommend_trend_bonus_affects_ranking(db_session):
    """Track in current trends should rank above a closer but non-trending track."""
    import datetime
    from api_gateway.db import TrackCatalog, Trend, _now
    from api_gateway.repositories.trends_repo import _current_week_monday

    # Two tracks with spotify ids
    for key, title, spot_id in [
        ("artist_a::track_a", "Track A", "spot_a"),
        ("artist_b::track_b", "Track B", "spot_b"),
    ]:
        db_session.add(TrackCatalog(
            track_key=key, title=title, artist=key.split("::")[0],
            source_first_seen="spotify", spotify_track_id=spot_id,
            external_url=f"https://open.spotify.com/track/{spot_id}",
            embed_url=f"https://open.spotify.com/embed/track/{spot_id}",
            album_art_url="", last_seen_at=_now(),
        ))

    # track_b is in this week's trends
    db_session.add(Trend(
        track_key="artist_b::track_b",
        week_of=_current_week_monday(),
        source="spotify",
        rank=1,
    ))
    await db_session.commit()

    mock_embedding = [0.1] * 768
    # track_a is closer (smaller distance) but track_b gets trend bonus
    candidates = [
        {"key": "artist_a::track_a", "distance": 0.05, "title": "Track A", "artist": "artist_a", "source": "spotify"},
        {"key": "artist_b::track_b", "distance": 0.10, "title": "Track B", "artist": "artist_b", "source": "spotify"},
    ]

    with patch("audio.api.chromadb_client.ChromaDBClient.__init__", return_value=None), \
         patch("api_gateway.services.recommender_service._build_context_embedding", new=AsyncMock(return_value=mock_embedding)), \
         patch("audio.api.chromadb_client.ChromaDBClient.get_track", return_value=None), \
         patch("audio.api.chromadb_client.ChromaDBClient.query_by_embedding", return_value=candidates):

        from api_gateway.services.recommender_service import recommend
        result = await recommend(db_session, context_text="test", image_paths=[])

    # track_b should win because trend_bonus (0.15) > extra distance (0.05)
    assert result["id"] == "spot_b"
