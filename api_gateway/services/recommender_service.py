"""Music recommendation: context embedding + reference centroid + Chroma query + trends re-rank."""
from __future__ import annotations

import logging
import math

from sqlalchemy.ext.asyncio import AsyncSession

from api_gateway.repositories import tracks_repo, trends_repo
from api_gateway.settings import settings

logger = logging.getLogger(__name__)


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
    embeddings = builder.embed()
    if not embeddings:
        raise RuntimeError("Gemini returned no embeddings for context")
    return [float(v) for v in embeddings[0].values]


async def _build_reference_centroid(db: AsyncSession) -> list[float] | None:
    from audio.api.chromadb_client import ChromaDBClient

    profile_tracks = await tracks_repo.get_reference_profile(db)
    if not profile_tracks:
        logger.warning("Reference profile is empty — recommending on context only")
        return None

    chroma = ChromaDBClient()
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

    v_context = await _build_context_embedding(context_text, image_paths)
    v_reference = await _build_reference_centroid(db)

    if v_reference:
        alpha = settings.RECOMMENDER_ALPHA
        beta = settings.RECOMMENDER_BETA
        combined = [alpha * c + beta * r for c, r in zip(v_context, v_reference)]
    else:
        combined = v_context

    query_vector = _normalize_vector(combined)

    chroma = ChromaDBClient()
    # query_by_embedding returns list[dict] with keys: key, distance, title, artist, source
    candidates = chroma.query_by_embedding(query_vector, n_results=30)
    if not candidates:
        logger.warning("Chroma query returned no results")
        return None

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
        logger.warning("No candidates with spotify_track_id found")
        return None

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
