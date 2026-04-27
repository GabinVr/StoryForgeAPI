"""Music recommendation: context embedding + reference centroid + Chroma query + trends re-rank."""
from __future__ import annotations

import asyncio
import logging
import math

from sqlalchemy.ext.asyncio import AsyncSession

from api_gateway.repositories import tracks_repo, trends_repo
from api_gateway.settings import settings

logger = logging.getLogger(__name__)


def _spotify_track_dict(item: dict) -> dict | None:
    """Shape a Spotipy track item into our SpotifyTrack response dict.

    Returns None if the item lacks a Spotify track ID.
    """
    track_id = item.get("id")
    if not track_id:
        return None
    artists = item.get("artists") or []
    artist_name = artists[0].get("name") if artists else None
    album = item.get("album") or {}
    images = album.get("images") or []
    album_art_url = images[0].get("url") if images else ""
    external_urls = item.get("external_urls") or {}
    return {
        "id": track_id,
        "name": item.get("name") or "Unknown",
        "artist": artist_name or "Unknown",
        "external_url": external_urls.get("spotify") or f"https://open.spotify.com/track/{track_id}",
        "embed_url": f"https://open.spotify.com/embed/track/{track_id}",
        "album_art_url": album_art_url or "",
    }


async def _spotify_search_fallback(context_text: str) -> dict | None:
    """When the vector store has no candidates, fall back to a Spotify text search.

    Runs spotipy synchronously in a thread pool. Returns a SpotifyTrack-shaped dict
    or None if the search yielded nothing useful.
    """
    def _search() -> dict | None:
        try:
            from audio.api.spotify import SpotifyClient

            client = SpotifyClient(spotify_client_id=None, spotify_client_secret=None)
            # Pick the first 80 chars to keep the query reasonable
            query = (context_text or "").strip()[:80] or "music"
            results = client.sp.search(q=query, type="track", limit=5)
            items = (results.get("tracks") or {}).get("items") or []
            for item in items:
                shaped = _spotify_track_dict(item)
                if shaped is not None:
                    return shaped
            return None
        except Exception as exc:
            logger.warning("Spotify search fallback failed: %s", exc)
            return None

    return await asyncio.get_event_loop().run_in_executor(None, _search)


def _normalize_vector(v: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in v))
    if norm == 0:
        return v
    return [x / norm for x in v]


def _weighted_mean(vectors: list[list[float]], weights: list[float]) -> list[float]:
    if not vectors:
        return []
    dim = len(vectors[0])
    total_weight = sum(weights)
    result = [0.0] * dim
    for vec, w in zip(vectors, weights):
        for i, val in enumerate(vec):
            result[i] += val * (w / total_weight)
    return result


async def _build_context_embedding(context_text: str, image_paths: list[str]) -> list[float]:
    from audio.api.google_embeddings import GoogleEmbeddingsClient

    client = GoogleEmbeddingsClient()
    builder = client.build_request().add_text(context_text)
    for path in image_paths[:6]:  # Gemini cap: 6 images per request
        builder = builder.add_image(path)

    # embed() is synchronous (blocking HTTP call) — run in a thread pool so it
    # never stalls the event loop while the image montage pipeline runs in parallel.
    loop = asyncio.get_event_loop()
    embeddings = await loop.run_in_executor(None, builder.embed)
    if not embeddings:
        raise RuntimeError("Gemini returned no embeddings for context")
    return [float(v) for v in embeddings[0].values]


async def _build_reference_centroid(db: AsyncSession) -> list[float] | None:
    from audio.api.chromadb_client import ChromaDBClient

    profile_tracks = await tracks_repo.get_reference_profile(db)
    if not profile_tracks:
        logger.warning("Reference profile is empty — recommending on context only")
        return None

    chroma = ChromaDBClient(
        host=settings.CHROMADB_HOST,
        port=settings.CHROMADB_PORT,
        collection_name=settings.CHROMADB_COLLECTION,
    )
    vecs: list[list[float]] = []
    weights: list[float] = []

    for ref_track in profile_tracks:
        track = chroma.get_track(ref_track.track_key)
        if track and track.get("features") is not None:
            vecs.append(track["features"])
            weights.append(ref_track.weight)

    if not vecs:
        logger.warning("Chroma has no embeddings for reference profile tracks")
        return None

    return _weighted_mean(vecs, weights)


async def recommend(
    db: AsyncSession,
    *,
    context_text: str,
    image_paths: list[str],
    last_track_key: str | None = None,
) -> dict | None:
    """Return a SpotifyTrack-shaped dict or None if no recommendation possible."""
    from audio.api.chromadb_client import ChromaDBClient

    try:
        v_context = await _build_context_embedding(context_text, image_paths)
    except Exception as exc:
        logger.warning("Context embedding failed (%s) — using Spotify search fallback", exc)
        return await _spotify_search_fallback(context_text)

    v_reference = await _build_reference_centroid(db)

    if v_reference:
        alpha = settings.RECOMMENDER_ALPHA
        beta = settings.RECOMMENDER_BETA
        combined = [alpha * c + beta * r for c, r in zip(v_context, v_reference)]
    else:
        combined = v_context

    query_vector = _normalize_vector(combined)

    chroma = ChromaDBClient(
        host=settings.CHROMADB_HOST,
        port=settings.CHROMADB_PORT,
        collection_name=settings.CHROMADB_COLLECTION,
    )
    # query_by_embedding returns list[dict] with keys: key, distance, title, artist, source
    try:
        candidates = chroma.query_by_embedding(query_vector, n_results=30)
    except Exception as exc:
        logger.warning("Chroma query raised (%s) — using Spotify search fallback", exc)
        return await _spotify_search_fallback(context_text)

    if not candidates:
        logger.warning("Chroma query returned no results — using Spotify search fallback")
        return await _spotify_search_fallback(context_text)

    # Log top candidates for debugging
    logger.info(f"Chroma returned {len(candidates)} candidates")
    for i, c in enumerate(candidates[:5]):
        logger.info(f"  [{i+1}] {c['artist']} - {c['title']} (distance: {c['distance']:.4f})")

    candidate_keys = [c["key"] for c in candidates]
    distance_map = {c["key"]: c["distance"] for c in candidates}

    trend_keys = await trends_repo.get_current_week_keys(db)
    tracks = await tracks_repo.get_tracks_with_spotify_ids(db, candidate_keys)
    track_map = {t.track_key: t for t in tracks}

    scored: list[tuple[float, str]] = []
    for key in candidate_keys:
        if key not in track_map:
            continue
        score = -distance_map.get(key, 0.0)
        if key in trend_keys:
            score += settings.RECOMMENDER_TREND_BONUS
        if key == last_track_key:
            score -= settings.RECOMMENDER_REPEAT_PENALTY
        scored.append((score, key))

    if not scored:
        logger.warning("No candidates with spotify_track_id found — using Spotify search fallback")
        return await _spotify_search_fallback(context_text)

    scored.sort(reverse=True)
    best_key = scored[0][1]
    track = track_map[best_key]

    return {
        "id": track.spotify_track_id,
        "name": track.title,
        "artist": track.artist,
        "external_url": track.external_url or f"https://open.spotify.com/track/{track.spotify_track_id}",
        "embed_url": track.embed_url or f"https://open.spotify.com/embed/track/{track.spotify_track_id}",
        "album_art_url": track.album_art_url or "",
    }
