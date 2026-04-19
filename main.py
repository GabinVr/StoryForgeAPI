from fastapi import FastAPI
from api_gateway.routes.me import me_router
from api_gateway.routes.auth import auth_router
from api_gateway.routes.stories import stories_router
from api_gateway.routes.jobs import jobs_router
from api_gateway.routes.assets import assets_router

import logging

logger = logging.getLogger("uvicorn.error")
logger.setLevel(logging.INFO)

api = FastAPI(title="StoryForgeAPI")
app = api

api.include_router(me_router)
api.include_router(auth_router)
api.include_router(stories_router)
api.include_router(jobs_router)
api.include_router(assets_router)
