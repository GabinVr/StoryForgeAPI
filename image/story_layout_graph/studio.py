import os

from story_layout_graph.graph import build_story_layout_graph
from story_layout_graph.llm import HeuristicStoryLayoutLLM, OpenAIStoryLayoutLLM


def _default_llm():
    if os.getenv("OPENAI_API_KEY"):
        return OpenAIStoryLayoutLLM(model=os.getenv("OPENAI_MODEL", "gpt-4.1"))
    return HeuristicStoryLayoutLLM()


graph = build_story_layout_graph(llm=_default_llm())
