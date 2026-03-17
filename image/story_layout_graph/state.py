from typing import TypedDict

from story_layout_graph.models import LayoutState


class StoryLayoutState(TypedDict, total=False):
    layout_state: LayoutState
