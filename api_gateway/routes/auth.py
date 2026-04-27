from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, Query, Request, Response
from fastapi.responses import RedirectResponse
from sqlalchemy.ext.asyncio import AsyncSession

from api_gateway.deps import get_db, get_current_user
from api_gateway.db import User
from api_gateway.repositories import sessions_repo
from api_gateway.services import auth_service, profile_service
from api_gateway.settings import settings

router = APIRouter(prefix="/auth", tags=["auth"])


@router.get("/spotify/login")
async def spotify_login(return_to: str | None = Query(default=None)):
    """Start Spotify OAuth — returns 302 redirect to Spotify."""
    url, _state = auth_service.get_authorization_url(return_to)
    return RedirectResponse(url, status_code=302)


@router.get("/spotify/callback")
async def spotify_callback(
    request: Request,
    background_tasks: BackgroundTasks,
    code: str = Query(...),
    state: str = Query(...),
    db: AsyncSession = Depends(get_db),
):
    """Spotify redirects here — creates session cookie and redirects to frontend.

    Kicks off a background task to build the user's taste profile (if none exists yet)
    from their Spotify top tracks.  The task runs after the redirect is sent so it
    never delays the user-facing response.
    """
    session, return_to = await auth_service.handle_callback(code=code, state=state, db=db)

    background_tasks.add_task(
        profile_service.build_taste_profile_if_empty,
        session.user_id,
        request.app.state.session_maker,
    )

    response = RedirectResponse(url=return_to, status_code=302)
    response.set_cookie(
        key=settings.SESSION_COOKIE_NAME,
        value=session.sid,
        httponly=True,
        samesite="lax",
        max_age=settings.SESSION_TTL_DAYS * 86400,
    )
    return response


@router.post("/logout", status_code=204)
async def logout(
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db),
):
    sid = request.cookies.get(settings.SESSION_COOKIE_NAME)
    if sid:
        await sessions_repo.delete_session(db, sid)
    response.delete_cookie(settings.SESSION_COOKIE_NAME)
