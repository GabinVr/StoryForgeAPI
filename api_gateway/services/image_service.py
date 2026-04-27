"""Wraps the image/ LangGraph pipeline and curator/smart_crop for montage mode."""
from __future__ import annotations

import asyncio
import functools
import logging
import os
import shutil
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

_IMAGE_DIR = Path(__file__).parent.parent.parent / "image"
_resources = None  # CuratorResources, lazily instantiated once
_llm = None        # StoryLayoutLLM, lazily instantiated once


def _ensure_image_path():
    if str(_IMAGE_DIR) not in sys.path:
        sys.path.insert(0, str(_IMAGE_DIR))


def _get_resources():
    global _resources
    if _resources is None:
        _ensure_image_path()
        from curator.resources import CuratorResources
        _resources = CuratorResources()
        logger.info(
            "CuratorResources singleton initialized (device=%s)",
            getattr(_resources, "device", "unknown"),
        )
    return _resources


def _get_llm():
    global _llm
    if _llm is None:
        _ensure_image_path()
        from story_layout_graph import HeuristicStoryLayoutLLM, OpenAIStoryLayoutLLM
        if os.getenv("OPENAI_API_KEY"):
            try:
                _llm = OpenAIStoryLayoutLLM()
                logger.info("Using OpenAIStoryLayoutLLM")
            except Exception as exc:
                logger.warning(
                    "OpenAI LLM init failed, falling back to heuristic: %s", exc
                )
                _llm = HeuristicStoryLayoutLLM()
        else:
            _llm = HeuristicStoryLayoutLLM()
            logger.info("OPENAI_API_KEY missing — using HeuristicStoryLayoutLLM")
    return _llm


async def run_montage_pipeline(
    *,
    context_text: str,
    language: str,
    image_paths: list[str],
    output_dir: Path,
) -> str:
    """Run the full LangGraph montage pipeline. Returns path to the output PNG."""
    _ensure_image_path()
    from story_layout_graph import run_story_layout_graph
    from story_layout_graph.models import StoryRequest

    output_dir.mkdir(parents=True, exist_ok=True)

    if not image_paths:
        raise RuntimeError("No source images provided to montage pipeline")

    # story_service writes all sources for a single story into one dir
    image_directory = str(Path(image_paths[0]).parent)

    story_request = StoryRequest(
        text=context_text,
        language=language,
        target_ratio="4:5",
        max_images=min(len(image_paths), 4),
    )

    result = await _run_in_executor(
        run_story_layout_graph,
        story_request,
        image_directory,
        _get_llm(),
        _get_resources(),
        str(output_dir),
    )

    # result is a LayoutState dataclass (see image/story_layout_graph/graph.py)
    preview = getattr(result, "selected_preview", None)
    if preview is None:
        raise RuntimeError("Image pipeline returned no preview")

    preview_path = getattr(preview, "preview_path", None) or str(preview)
    output_png = output_dir / "final.png"
    shutil.copy(preview_path, output_png)
    return str(output_png)


async def _run_in_executor(fn, *args):
    """Run a synchronous function in a thread pool to avoid blocking the event loop."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, functools.partial(fn, *args))


async def pre_warm_models() -> None:
    """Pre-load all heavy ML models in a background thread at server startup.

    Runs concurrently with normal request handling.  Errors are caught and
    logged — a pre-warm failure never prevents the server from starting or
    accepting requests.  The models are cached in module-level singletons so
    the first real job pays no extra loading cost.
    """
    def _load():
        try:
            res = _get_resources()
            # CLIP + BRISQUE — loaded by get_clip_bundle / get_brisque_algorithm
            # (CuratorResources.__post_init__ only sets dtype; actual model load
            # happens on first use).  Trigger both now so the first job is instant.
            res.get_clip_bundle()
            logger.info("Pre-warm: CLIP ready")
            res.get_saliency_bundle()   # BiRefNet — the expensive one
            logger.info("Pre-warm: BiRefNet ready")
            res.get_face_detector()     # MTCNN — fast but nice to have warm
            logger.info("Pre-warm: face detector ready")
            _get_llm()                  # OpenAI / Heuristic LLM
            logger.info("Pre-warm: LLM ready")
        except Exception as exc:
            logger.warning("Model pre-warm encountered an error (non-fatal): %s", exc)

    loop = asyncio.get_event_loop()
    asyncio.ensure_future(loop.run_in_executor(None, _load))
