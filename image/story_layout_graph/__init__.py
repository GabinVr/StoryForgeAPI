from story_layout_graph.llm import HeuristicStoryLayoutLLM, OpenAIStoryLayoutLLM, StoryLayoutLLM
from story_layout_graph.models import ImageCandidate, LayoutState, Slot, StoryRequest, Template, TextOverlayDecision

try:
    from story_layout_graph.graph import build_story_layout_graph, run_story_layout_graph
except ModuleNotFoundError as exc:
    if exc.name != "langgraph":
        raise

    def _missing_langgraph(*args, **kwargs):
        raise ModuleNotFoundError(
            "langgraph is required to build or run the story layout graph. "
            "Install dependencies from requirements.txt first."
        ) from exc

    build_story_layout_graph = _missing_langgraph
    run_story_layout_graph = _missing_langgraph

__all__ = [
    "build_story_layout_graph",
    "run_story_layout_graph",
    "HeuristicStoryLayoutLLM",
    "ImageCandidate",
    "LayoutState",
    "OpenAIStoryLayoutLLM",
    "Slot",
    "StoryLayoutLLM",
    "StoryRequest",
    "Template",
    "TextOverlayDecision",
]
