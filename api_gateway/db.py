from __future__ import annotations

import datetime
import uuid
from typing import Optional

from sqlalchemy import Date, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


def _now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def _ensure_utc(dt: datetime.datetime) -> datetime.datetime:
    """Make a datetime timezone-aware (UTC) if it isn't already."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=datetime.timezone.utc)
    return dt


def _new_id() -> str:
    return str(uuid.uuid4())


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_new_id)
    display_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    email: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    locale: Mapped[str] = mapped_column(Text, default="fr")
    avatar_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime.datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime.datetime] = mapped_column(DateTime(timezone=True), default=_now)


class SpotifyConnection(Base):
    __tablename__ = "spotify_connections"

    user_id: Mapped[str] = mapped_column(String, ForeignKey("users.id"), primary_key=True)
    spotify_user_id: Mapped[str] = mapped_column(Text, unique=True)
    display_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    avatar_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    product: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    access_token: Mapped[str] = mapped_column(Text)
    refresh_token: Mapped[str] = mapped_column(Text)
    expires_at: Mapped[datetime.datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime.datetime] = mapped_column(DateTime(timezone=True), default=_now)


class Session(Base):
    __tablename__ = "sessions"

    sid: Mapped[str] = mapped_column(String, primary_key=True, default=_new_id)
    user_id: Mapped[str] = mapped_column(String, ForeignKey("users.id"))
    expires_at: Mapped[datetime.datetime] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime.datetime] = mapped_column(DateTime(timezone=True), default=_now)


class Story(Base):
    __tablename__ = "stories"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_new_id)
    user_id: Mapped[str] = mapped_column(String, ForeignKey("users.id"))
    status: Mapped[str] = mapped_column(Text, default="pending")
    language: Mapped[str] = mapped_column(Text)
    context_text: Mapped[str] = mapped_column(Text)
    output_type: Mapped[str] = mapped_column(Text, default="montage")
    image_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_retention_until: Mapped[datetime.datetime] = mapped_column(DateTime(timezone=True))
    source_story_id: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    track_data: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime.datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime.datetime] = mapped_column(DateTime(timezone=True), default=_now)


class StoryAsset(Base):
    __tablename__ = "story_assets"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_new_id)
    story_id: Mapped[str] = mapped_column(String, ForeignKey("stories.id"))
    role: Mapped[str] = mapped_column(Text)
    path: Mapped[str] = mapped_column(Text)
    mime_type: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime.datetime] = mapped_column(DateTime(timezone=True), default=_now)


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_new_id)
    user_id: Mapped[str] = mapped_column(String, ForeignKey("users.id"))
    story_id: Mapped[Optional[str]] = mapped_column(String, ForeignKey("stories.id"), nullable=True)
    job_type: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, default="queued")
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime.datetime] = mapped_column(DateTime(timezone=True), default=_now)
    started_at: Mapped[Optional[datetime.datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[Optional[datetime.datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class TrackCatalog(Base):
    __tablename__ = "tracks_catalog"

    track_key: Mapped[str] = mapped_column(String, primary_key=True)
    title: Mapped[str] = mapped_column(Text)
    artist: Mapped[str] = mapped_column(Text)
    spotify_track_id: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    external_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    embed_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    album_art_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_first_seen: Mapped[str] = mapped_column(Text)
    last_seen_at: Mapped[datetime.datetime] = mapped_column(DateTime(timezone=True), default=_now)


class Trend(Base):
    __tablename__ = "trends"

    track_key: Mapped[str] = mapped_column(String, primary_key=True)
    week_of: Mapped[datetime.date] = mapped_column(Date, primary_key=True)
    source: Mapped[str] = mapped_column(Text, primary_key=True)
    rank: Mapped[int] = mapped_column(Integer)


class ReferenceProfileTrack(Base):
    __tablename__ = "reference_profile_tracks"

    track_key: Mapped[str] = mapped_column(String, primary_key=True)
    weight: Mapped[float] = mapped_column(Float)
    updated_at: Mapped[datetime.datetime] = mapped_column(DateTime(timezone=True), default=_now)


def create_engine(url: str):
    return create_async_engine(url, echo=False)


def create_session_maker(engine):
    return async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
