"""FastAPI application factory."""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api_gateway.db import Base, create_engine, create_session_maker
from api_gateway.logging_config import configure_logging
from api_gateway.settings import settings

configure_logging(level=getattr(settings, "LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine = create_engine(settings.DATABASE_URL)
    session_maker = create_session_maker(engine)
    app.state.session_maker = session_maker

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables ensured")

    storage = Path(settings.STORAGE_ROOT)
    (storage / "sources").mkdir(parents=True, exist_ok=True)
    (storage / "outputs").mkdir(parents=True, exist_ok=True)

    from api_gateway.workers.runner import recover_running_jobs, start_worker
    from api_gateway.services.image_service import pre_warm_models

    await recover_running_jobs(session_maker)
    worker_task = asyncio.create_task(start_worker(session_maker))
    logger.info("Worker started")

    # Pre-load heavy ML models (CLIP, BiRefNet, MTCNN) in the background so
    # the first story generation job pays no cold-start cost.
    await pre_warm_models()
    logger.info("Model pre-warming started in background")

    yield

    worker_task.cancel()
    try:
        await worker_task
    except asyncio.CancelledError:
        pass
    await engine.dispose()
    logger.info("Shutdown complete")


def create_app() -> FastAPI:
    app = FastAPI(title="StoryForgeAPI", lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[settings.FRONTEND_BASE_URL],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    from api_gateway.routes.auth import router as auth_router
    from api_gateway.routes.profile import router as profile_router
    from api_gateway.routes.stories import router as stories_router
    from api_gateway.routes.jobs import router as jobs_router
    from api_gateway.routes.assets import router as assets_router

    app.include_router(auth_router)
    app.include_router(profile_router)
    app.include_router(stories_router)
    app.include_router(jobs_router)
    app.include_router(assets_router)

    @app.get("/healthz", tags=["meta"])
    async def healthz():
        return {"status": "ok"}

    return app
