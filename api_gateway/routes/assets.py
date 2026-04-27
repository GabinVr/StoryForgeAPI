from __future__ import annotations

import mimetypes
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession

from api_gateway.db import User
from api_gateway.deps import get_current_user, get_db
from api_gateway.services.story_service import require_story_owner

router = APIRouter(prefix="/stories", tags=["assets"])


def _media_type_for(path: Path) -> str:
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "image/png"


@router.get("/{story_id}/image")
async def get_story_image(
    story_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    story = await require_story_owner(db, story_id, current_user)
    if not story.image_path:
        raise HTTPException(status_code=404, detail="No image available for this story")
    path = Path(story.image_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Image file not found")
    return FileResponse(path, media_type=_media_type_for(path))


@router.get("/{story_id}/download")
async def download_story_image(
    story_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    story = await require_story_owner(db, story_id, current_user)
    if not story.image_path:
        raise HTTPException(status_code=404, detail="No image available for this story")
    path = Path(story.image_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Image file not found")
    media_type = _media_type_for(path)
    return FileResponse(
        path,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="story_{story_id}{path.suffix}"'},
    )
