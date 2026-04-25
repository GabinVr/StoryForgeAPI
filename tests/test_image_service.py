"""Tests for image_service.run_montage_pipeline — LangGraph pipeline mocked."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


def _mock_story_layout_modules():
    """Return a context manager that stubs story_layout_graph + curator imports."""
    mock_slg = MagicMock()
    mock_models = MagicMock()
    mock_models.StoryRequest = MagicMock
    mock_curator = MagicMock()
    mock_curator_resources = MagicMock()
    return patch.dict(sys.modules, {
        "story_layout_graph": mock_slg,
        "story_layout_graph.models": mock_models,
        "curator": mock_curator,
        "curator.resources": mock_curator_resources,
    })


@pytest.fixture(autouse=True)
def _reset_service_singletons():
    """Reset module-level singletons before and after each test."""
    import api_gateway.services.image_service as svc
    svc._resources = None
    svc._llm = None
    yield
    svc._resources = None
    svc._llm = None


async def test_run_montage_pipeline_returns_output_path(tmp_path):
    src_png = tmp_path / "source.png"
    src_png.write_bytes(b"\x89PNG fake")

    mock_preview = MagicMock()
    mock_preview.preview_path = str(src_png)
    mock_result = MagicMock()
    mock_result.selected_preview = mock_preview

    with _mock_story_layout_modules(), \
         patch("api_gateway.services.image_service._run_in_executor") as mock_exec:
        mock_exec.return_value = mock_result

        from api_gateway.services.image_service import run_montage_pipeline
        output = await run_montage_pipeline(
            context_text="Beach day",
            language="fr",
            image_paths=[str(src_png)],
            output_dir=tmp_path / "outputs",
        )

    assert output.endswith("final.png")
    assert Path(output).exists()


async def test_run_montage_pipeline_raises_when_no_preview(tmp_path):
    mock_result = MagicMock()
    mock_result.selected_preview = None

    with _mock_story_layout_modules(), \
         patch("api_gateway.services.image_service._run_in_executor") as mock_exec:
        mock_exec.return_value = mock_result

        from api_gateway.services.image_service import run_montage_pipeline
        with pytest.raises(RuntimeError, match="no preview"):
            await run_montage_pipeline(
                context_text="test",
                language="en",
                image_paths=["/fake/path.jpg"],
                output_dir=tmp_path / "outputs",
            )


async def test_run_montage_pipeline_preview_as_string(tmp_path):
    """Handles pipelines that return preview as a plain string path."""
    src_png = tmp_path / "preview.png"
    src_png.write_bytes(b"\x89PNG fake")

    mock_result = MagicMock()
    mock_result.selected_preview = str(src_png)

    with _mock_story_layout_modules(), \
         patch("api_gateway.services.image_service._run_in_executor") as mock_exec:
        mock_exec.return_value = mock_result

        from api_gateway.services.image_service import run_montage_pipeline
        output = await run_montage_pipeline(
            context_text="Mountain hike",
            language="en",
            image_paths=[str(src_png)],
            output_dir=tmp_path / "outputs",
        )

    assert output.endswith("final.png")


async def test_run_montage_pipeline_rejects_empty_image_paths(tmp_path):
    with _mock_story_layout_modules():
        from api_gateway.services.image_service import run_montage_pipeline
        with pytest.raises(RuntimeError, match="No source images"):
            await run_montage_pipeline(
                context_text="nothing",
                language="en",
                image_paths=[],
                output_dir=tmp_path / "outputs",
            )
