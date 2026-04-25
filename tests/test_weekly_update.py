"""Tests for the weekly audio enrichment job: dedup, skip, and catalog sync hook."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from audio.jobs.weekly_update import (
    CatalogSync,
    ProcessedTrack,
    TrackCandidate,
    WeeklyAudioUpdateJob,
)


class _FakeProvider:
    def __init__(self, tracks: list[TrackCandidate]):
        self._tracks = tracks

    def get_top_tracks(self, limit: int):
        return self._tracks[:limit]


class _InMemoryRepo:
    def __init__(self, preloaded: set[str] | None = None):
        self._keys = set(preloaded or set())
        self.saved: list[ProcessedTrack] = []

    def has(self, track_key: str) -> bool:
        return track_key in self._keys

    def save(self, track: ProcessedTrack) -> None:
        self.saved.append(track)
        self._keys.add(track.key)


class _FakePreviewProvider:
    def __init__(self, return_path: Path | None):
        self._return_path = return_path

    def download_preview(self, title: str, artist: str):
        return self._return_path


class _FakeExtractor:
    def __init__(self, features):
        self._features = features

    def extract(self, audio_path: Path):
        return self._features


def test_job_dedupes_across_providers(tmp_path):
    track = TrackCandidate(title="Creep", artist="Radiohead", source="spotify")
    providers = [_FakeProvider([track]), _FakeProvider([track])]
    repo = _InMemoryRepo()
    preview_file = tmp_path / "preview.mp4"
    preview_file.write_bytes(b"fake")

    job = WeeklyAudioUpdateJob(
        providers=providers,
        repository=repo,
        preview_provider=_FakePreviewProvider(preview_file),
        feature_extractor=_FakeExtractor([0.1, 0.2, 0.3]),
    )
    stats = job.run(limit_per_provider=10)

    assert stats.discovered == 1
    assert stats.processed == 1
    assert len(repo.saved) == 1


def test_job_skips_already_processed_tracks(tmp_path):
    track = TrackCandidate(title="Creep", artist="Radiohead", source="spotify")
    repo = _InMemoryRepo(preloaded={track.key})

    job = WeeklyAudioUpdateJob(
        providers=[_FakeProvider([track])],
        repository=repo,
        preview_provider=_FakePreviewProvider(None),
        feature_extractor=_FakeExtractor([0.1]),
    )
    stats = job.run(limit_per_provider=10)

    assert stats.already_processed == 1
    assert stats.processed == 0
    assert repo.saved == []


def test_job_skips_tracks_without_preview(tmp_path):
    track = TrackCandidate(title="NoPreview", artist="Foo", source="spotify")
    repo = _InMemoryRepo()

    job = WeeklyAudioUpdateJob(
        providers=[_FakeProvider([track])],
        repository=repo,
        preview_provider=_FakePreviewProvider(None),
        feature_extractor=_FakeExtractor([0.1]),
    )
    stats = job.run(limit_per_provider=10)

    assert stats.skipped_no_audio == 1
    assert stats.processed == 0


def test_job_records_feature_extraction_failure(tmp_path):
    track = TrackCandidate(title="Broken", artist="Foo", source="spotify")
    preview_file = tmp_path / "preview.mp4"
    preview_file.write_bytes(b"fake")

    job = WeeklyAudioUpdateJob(
        providers=[_FakeProvider([track])],
        repository=_InMemoryRepo(),
        preview_provider=_FakePreviewProvider(preview_file),
        feature_extractor=_FakeExtractor(None),
    )
    stats = job.run(limit_per_provider=10)

    assert stats.failed_feature_extraction == 1
    assert stats.processed == 0


def test_catalog_sync_called_with_discovered_candidates(tmp_path):
    track = TrackCandidate(
        title="Creep", artist="Radiohead", source="spotify",
        spotify_track_id="spot_creep", external_url="https://open.spotify.com/track/spot_creep",
    )
    sync = MagicMock(spec=CatalogSync)
    preview_file = tmp_path / "preview.mp4"
    preview_file.write_bytes(b"fake")

    job = WeeklyAudioUpdateJob(
        providers=[_FakeProvider([track])],
        repository=_InMemoryRepo(),
        preview_provider=_FakePreviewProvider(preview_file),
        feature_extractor=_FakeExtractor([0.1]),
        catalog_sync=sync,
    )
    job.run(limit_per_provider=10)

    sync.sync_week.assert_called_once()
    synced = sync.sync_week.call_args[0][0]
    assert len(synced) == 1
    assert synced[0].spotify_track_id == "spot_creep"


def test_catalog_sync_failure_does_not_abort_job(tmp_path):
    """A Postgres outage should not prevent the embedding work from running."""
    track = TrackCandidate(title="Creep", artist="Radiohead", source="spotify")
    sync = MagicMock(spec=CatalogSync)
    sync.sync_week.side_effect = RuntimeError("postgres down")
    preview_file = tmp_path / "preview.mp4"
    preview_file.write_bytes(b"fake")
    repo = _InMemoryRepo()

    job = WeeklyAudioUpdateJob(
        providers=[_FakeProvider([track])],
        repository=repo,
        preview_provider=_FakePreviewProvider(preview_file),
        feature_extractor=_FakeExtractor([0.1]),
        catalog_sync=sync,
    )
    stats = job.run(limit_per_provider=10)

    assert stats.processed == 1
    assert len(repo.saved) == 1
