from __future__ import annotations

import datetime
from typing import Optional

from pydantic import BaseModel


class SpotifyTrack(BaseModel):
    id: str
    name: str
    artist: str
    external_url: str
    embed_url: str
    album_art_url: str


class SpotifyProfile(BaseModel):
    connected: bool
    spotify_user_id: Optional[str] = None
    display_name: Optional[str] = None
    avatar_url: Optional[str] = None
    product: Optional[str] = None
    updated_at: Optional[datetime.datetime] = None


class UserProfile(BaseModel):
    id: str
    display_name: Optional[str] = None
    email: Optional[str] = None
    locale: str
    avatar_url: Optional[str] = None
    spotify: SpotifyProfile


class JobStatus(BaseModel):
    id: str
    story_id: Optional[str] = None
    job_type: str
    status: str
    error_message: Optional[str] = None
    created_at: datetime.datetime
    started_at: Optional[datetime.datetime] = None
    finished_at: Optional[datetime.datetime] = None


class StorySummary(BaseModel):
    id: str
    status: str
    language: str
    context_text: str
    created_at: datetime.datetime
    image_url: Optional[str] = None
    download_url: Optional[str] = None
    source_story_id: Optional[str] = None
    track: Optional[SpotifyTrack] = None


class StoryDetail(StorySummary):
    updated_at: datetime.datetime
    source_retention_until: datetime.datetime
