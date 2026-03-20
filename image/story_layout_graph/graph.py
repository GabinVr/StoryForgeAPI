from dataclasses import replace
from pathlib import Path
from typing import Optional

from langgraph.graph import END, START, StateGraph

from curator.resources import CuratorResources
from story_layout_graph.llm import HeuristicStoryLayoutLLM, StoryLayoutLLM
from story_layout_graph.models import LayoutState, StoryRequest, ensure_output_dir, ensure_request
from story_layout_graph.state import StoryLayoutState
from story_layout_graph.tools import (
    analyze_images,
    build_layout,
    edit_layout,
    evaluate_layout,
    render_layout_preview,
    render_layout_preview_candidates,
    score_templates,
    suggest_templates,
)


def build_story_layout_graph(
    llm: Optional[StoryLayoutLLM] = None,
    resources: Optional[CuratorResources] = None,
):
    llm = llm or HeuristicStoryLayoutLLM()
    resources = resources or CuratorResources()

    def analyze_story_request_node(state: StoryLayoutState):
        layout_state = state["layout_state"]
        layout_state.story_analysis = llm.analyze_story_request(layout_state.story_request)
        return {"layout_state": layout_state}

    def analyze_images_node(state: StoryLayoutState):
        layout_state = state["layout_state"]
        layout_state.image_candidates = analyze_images(
            image_directory=layout_state.image_directory,
            max_images=layout_state.story_request.max_images,
            resources=resources,
        )
        return {"layout_state": layout_state}

    def select_template_node(state: StoryLayoutState):
        layout_state = state["layout_state"]
        layout_state.compatible_templates = suggest_templates(layout_state)
        layout_state.scored_templates = score_templates(layout_state)
        layout_state.built_layouts = build_layout(layout_state, resources=resources)

        for index, layout in enumerate(layout_state.built_layouts):
            layout_state.built_layouts[index] = replace_with_evaluation(
                layout,
                layout_state.story_request,
                layout_state.display_text,
            )

        if not layout_state.built_layouts:
            layout_state.selected_template = None
            layout_state.selection_reason = "No compatible template was produced."
            return {"layout_state": layout_state}

        if len(layout_state.built_layouts) == 1:
            layout_state.selected_template = layout_state.built_layouts[0]
            layout_state.selection_reason = "Single compatible template candidate."
            return {"layout_state": layout_state}

        decision = llm.choose_template(
            story_request=layout_state.story_request,
            story_analysis=layout_state.story_analysis,
            image_candidates=layout_state.image_candidates,
            templates=layout_state.built_layouts,
        )
        layout_state.selected_template = next(
            (layout for layout in layout_state.built_layouts if layout.template_id == decision.template_id),
            layout_state.built_layouts[0],
        )
        layout_state.selection_reason = decision.rationale
        return {"layout_state": layout_state}

    def render_photo_layout_node(state: StoryLayoutState):
        layout_state = state["layout_state"]
        ensure_output_dir(layout_state.output_dir)
        layout_state.base_previews = render_layout_preview_candidates(
            layouts=layout_state.built_layouts,
            image_candidates=layout_state.image_candidates,
            story_request=layout_state.story_request,
            display_text="",
            output_dir=Path(layout_state.output_dir),
            resources=resources,
        )
        if layout_state.selected_template is not None:
            layout_state.selected_base_preview = next(
                (preview for preview in layout_state.base_previews if preview.template_id == layout_state.selected_template.template_id),
                None,
            )
        return {"layout_state": layout_state}

    def decide_text_overlay_node(state: StoryLayoutState):
        layout_state = state["layout_state"]
        if layout_state.selected_template is None or layout_state.story_analysis is None:
            layout_state.should_render_text = False
            layout_state.display_text = ""
            layout_state.text_decision_reason = "No selected template available for text decision."
            return {"layout_state": layout_state}

        decision = llm.decide_text_overlay(
            story_request=layout_state.story_request,
            story_analysis=layout_state.story_analysis,
            template=layout_state.selected_template,
            image_candidates=layout_state.image_candidates,
            preview_path=layout_state.selected_base_preview.preview_path if layout_state.selected_base_preview else None,
        )
        layout_state.should_render_text = decision.should_render_text
        layout_state.display_text = decision.display_text
        layout_state.text_decision_reason = decision.rationale
        return {"layout_state": layout_state}

    def render_selected_layout_node(state: StoryLayoutState):
        layout_state = state["layout_state"]
        ensure_output_dir(layout_state.output_dir)
        if layout_state.selected_template is None:
            layout_state.selected_preview = None
            layout_state.rendered_previews = []
            return {"layout_state": layout_state}

        if layout_state.should_render_text and layout_state.display_text.strip():
            layout_state.selected_preview = render_layout_preview(
                layout=layout_state.selected_template,
                image_candidates=layout_state.image_candidates,
                story_request=layout_state.story_request,
                display_text=layout_state.display_text,
                output_dir=Path(layout_state.output_dir),
                resources=resources,
            )
        else:
            layout_state.selected_preview = layout_state.selected_base_preview

        layout_state.rendered_previews = [layout_state.selected_preview] if layout_state.selected_preview is not None else []
        return {"layout_state": layout_state}

    def evaluate_selected_layout_node(state: StoryLayoutState):
        layout_state = state["layout_state"]
        if layout_state.selected_template is None:
            layout_state.layout_evaluation = None
        else:
            layout_state.layout_evaluation = evaluate_layout(
                layout_state.selected_template,
                layout_state.story_request,
                layout_state.display_text,
            )
            layout_state.selected_template = replace_with_evaluation(
                layout_state.selected_template,
                layout_state.story_request,
                layout_state.display_text,
            )
        return {"layout_state": layout_state}

    def edit_layout_node(state: StoryLayoutState):
        layout_state = state["layout_state"]
        if not layout_state.edit_request or layout_state.selected_template is None:
            return {"layout_state": layout_state}

        updated_template = llm.edit_layout(layout_state.selected_template, layout_state.edit_request)
        layout_state.selected_template = build_layout_after_edit(
            updated_template,
            layout_state,
            resources=resources,
        )
        layout_state.selected_preview = render_layout_preview(
            layout=layout_state.selected_template,
            image_candidates=layout_state.image_candidates,
            story_request=layout_state.story_request,
            display_text=layout_state.display_text,
            output_dir=Path(layout_state.output_dir),
            resources=resources,
        )
        layout_state.layout_evaluation = evaluate_layout(
            layout_state.selected_template,
            layout_state.story_request,
            layout_state.display_text,
        )
        return {"layout_state": layout_state}

    graph = StateGraph(StoryLayoutState)
    graph.add_node("analyze_story_request", analyze_story_request_node)
    graph.add_node("analyze_images", analyze_images_node)
    graph.add_node("select_template", select_template_node)
    graph.add_node("render_photo_layout", render_photo_layout_node)
    graph.add_node("decide_text_overlay", decide_text_overlay_node)
    graph.add_node("render_selected_layout", render_selected_layout_node)
    graph.add_node("evaluate_selected_layout", evaluate_selected_layout_node)
    graph.add_node("edit_layout", edit_layout_node)

    graph.add_edge(START, "analyze_story_request")
    graph.add_edge("analyze_story_request", "analyze_images")
    graph.add_edge("analyze_images", "select_template")
    graph.add_edge("select_template", "render_photo_layout")
    graph.add_edge("render_photo_layout", "decide_text_overlay")
    graph.add_edge("decide_text_overlay", "render_selected_layout")
    graph.add_edge("render_selected_layout", "evaluate_selected_layout")
    graph.add_edge("evaluate_selected_layout", "edit_layout")
    graph.add_edge("edit_layout", END)

    return graph.compile()


def replace_with_evaluation(template, story_request: StoryRequest, display_text: str = ""):
    return replace(template, evaluation=evaluate_layout(template, story_request, display_text))


def build_layout_after_edit(template, layout_state: LayoutState, resources: Optional[CuratorResources] = None):
    resources = resources or CuratorResources()
    temp_state = LayoutState(
        story_request=layout_state.story_request,
        image_directory=layout_state.image_directory,
        output_dir=layout_state.output_dir,
        image_candidates=layout_state.image_candidates,
        scored_templates=[template],
        story_analysis=layout_state.story_analysis,
    )
    built = build_layout(temp_state, resources=resources, max_candidates=1)
    if not built:
        return edit_layout(template, layout_state.edit_request)
    return replace_with_evaluation(built[0], layout_state.story_request, layout_state.display_text)


def run_story_layout_graph(
    story_request: StoryRequest | dict,
    image_directory: str,
    llm: Optional[StoryLayoutLLM] = None,
    resources: Optional[CuratorResources] = None,
    output_dir: str = "story_layout_graph/previews",
    edit_request: str = "",
):
    app = build_story_layout_graph(llm=llm, resources=resources)
    layout_state = LayoutState(
        story_request=ensure_request(story_request),
        image_directory=image_directory,
        output_dir=str(ensure_output_dir(output_dir)),
        edit_request=edit_request,
    )
    result = app.invoke({"layout_state": layout_state})
    return result["layout_state"]
