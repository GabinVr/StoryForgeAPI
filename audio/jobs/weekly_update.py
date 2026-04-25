"""Weekly batch job for audio feature enrichment.

This module is designed for scheduled execution.
1. Fetch weekly top tracks from one or more providers.
2. Check if a track was already processed.
3. Download a short audio preview.
4. Compute audio features.
5. Persist the result.

The implementation follows SOLID principles with explicit ports (Protocol) and
adapters so each concern can evolve independently.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, Sequence

if TYPE_CHECKING:
	from audio.api.google_embeddings import GoogleEmbeddingsClient
	from audio.api.itunes import iTunesClient
	from audio.api.lastfm import LastFMClient
	from audio.api.spotify import SpotifyClient

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrackCandidate:
	"""Normalized track representation used by the domain layer."""

	title: str
	artist: str
	source: str
	spotify_track_id: str | None = None
	external_url: str | None = None
	embed_url: str | None = None
	album_art_url: str | None = None

	@property
	def key(self) -> str:
		return _normalize_key(self.title, self.artist)


@dataclass(frozen=True)
class ProcessedTrack:
	"""Persisted representation of a processed track."""

	key: str
	title: str
	artist: str
	source: str
	features: list[float]


@dataclass(frozen=True)
class JobStats:
	"""Summary metrics for observability and alerting."""

	discovered: int
	already_processed: int
	processed: int
	skipped_no_audio: int
	failed_feature_extraction: int


class TopTracksProvider(Protocol):
	"""Port: fetch top tracks from a source."""

	def get_top_tracks(self, limit: int) -> Sequence[TrackCandidate]:
		...


class ProcessedTracksRepository(Protocol):
	"""Port: storage access for idempotency and persistence."""

	def has(self, track_key: str) -> bool:
		...

	def save(self, track: ProcessedTrack) -> None:
		...


class AudioPreviewProvider(Protocol):
	"""Port: fetch audio preview file for a track."""

	def download_preview(self, title: str, artist: str) -> Path | None:
		...


class AudioFeatureExtractor(Protocol):
	"""Port: compute feature vector from an audio file."""

	def extract(self, audio_path: Path) -> list[float] | None:
		...


def _normalize_key(title: str, artist: str) -> str:
	normalized_title = " ".join(title.strip().casefold().split())
	normalized_artist = " ".join(artist.strip().casefold().split())
	return f"{normalized_artist}::{normalized_title}"


class CatalogSync(Protocol):
	"""Port: persist catalog + trend metadata into a relational store."""

	def sync_week(self, candidates: Sequence["TrackCandidate"]) -> None:
		...


class WeeklyAudioUpdateJob:
	"""Application service orchestrating the weekly enrichment workflow."""

	def __init__(
		self,
		providers: Sequence[TopTracksProvider],
		repository: ProcessedTracksRepository,
		preview_provider: AudioPreviewProvider,
		feature_extractor: AudioFeatureExtractor,
		catalog_sync: "CatalogSync | None" = None,
	):
		if not providers:
			raise ValueError("At least one top-track provider is required.")
		self._providers = providers
		self._repository = repository
		self._preview_provider = preview_provider
		self._feature_extractor = feature_extractor
		self._catalog_sync = catalog_sync

	def run(self, limit_per_provider: int = 25) -> JobStats:
		logger.info("Starting weekly audio update with limit=%s", limit_per_provider)
		discovered_tracks = self._collect_deduplicated_tracks(limit_per_provider)

		if self._catalog_sync is not None and discovered_tracks:
			try:
				self._catalog_sync.sync_week(discovered_tracks)
			except Exception:
				logger.exception("Catalog sync failed; continuing with embedding work")

		already_processed = 0
		processed = 0
		skipped_no_audio = 0
		failed_feature_extraction = 0

		for candidate in discovered_tracks:
			if self._repository.has(candidate.key):
				already_processed += 1
				continue

			preview_path = self._preview_provider.download_preview(
				candidate.title, candidate.artist
			)
			if preview_path is None:
				skipped_no_audio += 1
				continue

			try:
				features = self._feature_extractor.extract(preview_path)
			finally:
				try:
					preview_path.unlink(missing_ok=True)
				except OSError:
					logger.warning("Could not remove temporary preview file %s", preview_path)

			if not features:
				failed_feature_extraction += 1
				continue

			self._repository.save(
				ProcessedTrack(
					key=candidate.key,
					title=candidate.title,
					artist=candidate.artist,
					source=candidate.source,
					features=features,
				)
			)
			processed += 1

		stats = JobStats(
			discovered=len(discovered_tracks),
			already_processed=already_processed,
			processed=processed,
			skipped_no_audio=skipped_no_audio,
			failed_feature_extraction=failed_feature_extraction,
		)
		logger.info("Weekly audio update finished: %s", asdict(stats))
		return stats

	def _collect_deduplicated_tracks(self, limit_per_provider: int) -> list[TrackCandidate]:
		by_key: dict[str, TrackCandidate] = {}
		for provider in self._providers:
			for track in provider.get_top_tracks(limit_per_provider):
				by_key.setdefault(track.key, track)
		return list(by_key.values())


class JsonProcessedTracksRepository:
	"""Simple JSON repository for local dev and batch idempotency."""

	def __init__(self, file_path: Path):
		self._file_path = file_path
		self._file_path.parent.mkdir(parents=True, exist_ok=True)
		if not self._file_path.exists():
			self._write_data([])

	def has(self, track_key: str) -> bool:
		return any(item.get("key") == track_key for item in self._read_data())

	def save(self, track: ProcessedTrack) -> None:
		payload = self._read_data()
		payload.append(asdict(track))
		self._write_data(payload)

	def _read_data(self) -> list[dict[str, Any]]:
		try:
			with self._file_path.open("r", encoding="utf-8") as stream:
				data = json.load(stream)
				if isinstance(data, list):
					return data
		except json.JSONDecodeError:
			logger.warning("Invalid JSON in %s, resetting file", self._file_path)
		return []

	def _write_data(self, payload: list[dict[str, Any]]) -> None:
		with self._file_path.open("w", encoding="utf-8") as stream:
			json.dump(payload, stream, ensure_ascii=False, indent=2)


class SpotifyTopTracksProvider:
	def __init__(self, client: "SpotifyClient"):
		self._client = client

	def get_top_tracks(self, limit: int) -> Sequence[TrackCandidate]:
		items = self._client.get_top_tracks(limit=limit)
		tracks: list[TrackCandidate] = []
		for item in items:
			title = str(item.get("name", "")).strip()
			artist = str((item.get("artists") or [{}])[0].get("name", "")).strip()
			if not title or not artist:
				continue
			spotify_id = item.get("id")
			external_url = (item.get("external_urls") or {}).get("spotify")
			embed_url = f"https://open.spotify.com/embed/track/{spotify_id}" if spotify_id else None
			album_art = ((item.get("album") or {}).get("images") or [{}])[0].get("url")
			tracks.append(TrackCandidate(
				title=title, artist=artist, source="spotify",
				spotify_track_id=spotify_id,
				external_url=external_url,
				embed_url=embed_url,
				album_art_url=album_art,
			))
		return tracks


class LastFMTopTracksProvider:
	def __init__(self, client: "LastFMClient"):
		self._client = client

	def get_top_tracks(self, limit: int) -> Sequence[TrackCandidate]:
		items = self._client.get_top_tracks(limit=limit)
		tracks: list[TrackCandidate] = []
		for item in items:
			track_obj = getattr(item, "item", None)
			if track_obj is None:
				continue
			title = str(getattr(track_obj, "title", "") or "").strip()
			artist_obj = getattr(track_obj, "artist", None)
			artist = str(getattr(artist_obj, "name", "") or "").strip()
			if title and artist:
				tracks.append(TrackCandidate(title=title, artist=artist, source="lastfm"))
		return tracks


class ITunesPreviewProvider:
	def __init__(self, client: "iTunesClient"):
		self._client = client

	def download_preview(self, title: str, artist: str) -> Path | None:
		return self._client.get_audio(song_title=title, artist_name=artist)


class GoogleAudioFeatureExtractor:
	def __init__(self, client: "GoogleEmbeddingsClient"):
		self._client = client

	def extract(self, audio_path: Path) -> list[float] | None:
		embeddings = self._client.get_audio_embedding(str(audio_path))
		if not embeddings:
			return None
		first_embedding = embeddings[0]
		values = getattr(first_embedding, "values", None)
		if not values:
			return None
		return [float(value) for value in values]


class PostgresCatalogSync:
	"""Batch-sync TrackCatalog + Trend rows to Postgres via async SQLAlchemy."""

	def __init__(self, database_url: str, source: str):
		self._database_url = database_url
		self._source = source

	def sync_week(self, candidates: Sequence[TrackCandidate]) -> None:
		import asyncio
		asyncio.run(self._async_sync_week(list(candidates)))

	async def _async_sync_week(self, candidates: list[TrackCandidate]) -> None:
		from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine, AsyncSession

		from api_gateway.db import Base
		from api_gateway.repositories.tracks_repo import upsert_track
		from api_gateway.repositories.trends_repo import _current_week_monday, upsert_trend

		engine = create_async_engine(self._database_url)
		async with engine.begin() as conn:
			await conn.run_sync(Base.metadata.create_all)
		session_maker = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
		week = _current_week_monday()

		async with session_maker() as db:
			for rank, cand in enumerate(candidates, start=1):
				await upsert_track(
					db,
					track_key=cand.key,
					title=cand.title,
					artist=cand.artist,
					source_first_seen=cand.source,
					spotify_track_id=cand.spotify_track_id,
					external_url=cand.external_url,
					embed_url=cand.embed_url,
					album_art_url=cand.album_art_url,
				)
				await upsert_trend(
					db,
					track_key=cand.key,
					week_of=week,
					source=self._source,
					rank=rank,
				)
		await engine.dispose()
		logger.info("Postgres catalog sync complete (%d candidates)", len(candidates))


def _build_providers_from_env(selected_sources: set[str]) -> list[TopTracksProvider]:
	from audio.api.lastfm import LastFMClient
	from audio.api.spotify import SpotifyClient

	providers: list[TopTracksProvider] = []
	if "spotify" in selected_sources:
		providers.append(SpotifyTopTracksProvider(SpotifyClient(None, None)))
	if "lastfm" in selected_sources:
		providers.append(LastFMTopTracksProvider(LastFMClient(None, None, None, None)))
	return providers


def build_job(
	selected_sources: set[str],
	repository_path: Path,
	backend: str = "json",
	postgres_sync: bool = False,
) -> WeeklyAudioUpdateJob:
	from audio.api.google_embeddings import GoogleEmbeddingsClient
	from audio.api.itunes import iTunesClient

	providers = _build_providers_from_env(selected_sources)

	if backend == "chromadb":
		from audio.api.chromadb_client import ChromaDBClient
		repository = ChromaDBClient()
	else:
		repository = JsonProcessedTracksRepository(repository_path)

	preview_provider = ITunesPreviewProvider(iTunesClient())
	feature_extractor = GoogleAudioFeatureExtractor(GoogleEmbeddingsClient())

	catalog_sync: CatalogSync | None = None
	if postgres_sync:
		from api_gateway.settings import settings
		# Best-effort primary source label for the trend rows.
		source = "spotify" if "spotify" in selected_sources else next(iter(selected_sources), "unknown")
		catalog_sync = PostgresCatalogSync(settings.DATABASE_URL, source=source)

	return WeeklyAudioUpdateJob(
		providers=providers,
		repository=repository,
		preview_provider=preview_provider,
		feature_extractor=feature_extractor,
		catalog_sync=catalog_sync,
	)


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Weekly audio track enrichment job")
	parser.add_argument(
		"--limit",
		type=int,
		default=int(os.getenv("WEEKLY_TRACK_LIMIT", "25")),
		help="Top tracks fetched per provider",
	)
	parser.add_argument(
		"--sources",
		type=str,
		default=os.getenv("WEEKLY_SOURCES", "spotify,lastfm"),
		help="Comma-separated sources: spotify,lastfm",
	)
	parser.add_argument(
		"--repository",
		type=str,
		default=os.getenv(
			"WEEKLY_REPOSITORY_FILE",
			"audio/data/processed_tracks.json",
		),
		help="Path to repository file for processed tracks",
	)
	parser.add_argument(
		"--backend",
		type=str,
		default=os.getenv("WEEKLY_BACKEND", "json"),
		choices=["json", "chromadb"],
		help="Repository backend: 'json' (default) or 'chromadb'",
	)
	parser.add_argument(
		"--postgres-sync",
		action="store_true",
		default=os.getenv("WEEKLY_POSTGRES_SYNC", "").lower() in ("1", "true", "yes"),
		help="Also upsert tracks_catalog + trends into Postgres",
	)
	parser.add_argument(
		"--log-level",
		type=str,
		default=os.getenv("LOG_LEVEL", "INFO"),
		help="Python log level",
	)
	return parser.parse_args()


def main() -> int:
	args = parse_args()
	logging.basicConfig(
		level=getattr(logging, args.log_level.upper(), logging.INFO),
		format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
	)

	selected_sources = {
		source.strip().casefold()
		for source in args.sources.split(",")
		if source.strip()
	}
	unsupported = selected_sources.difference({"spotify", "lastfm"})
	if unsupported:
		raise ValueError(f"Unsupported source(s): {sorted(unsupported)}")
	if not selected_sources:
		raise ValueError("At least one source must be selected")

	job = build_job(
		selected_sources=selected_sources,
		repository_path=Path(args.repository),
		backend=args.backend,
		postgres_sync=args.postgres_sync,
	)
	stats = job.run(limit_per_provider=args.limit)

	# Non-zero exit code can be used by orchestration to alert failures.
	if stats.processed == 0 and stats.discovered > 0:
		logger.warning("No tracks processed during this run.")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())

