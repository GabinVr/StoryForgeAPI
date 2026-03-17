from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from curator.entities import ImageCandidate as CuratorImageCandidate


@dataclass
class StoryRequest:
    text: str
    ambiance: str = ""
    occasion: str = ""
    text_importance: str = "medium"
    visual_style: str = ""
    max_images: int = 5
    target_ratio: str = "4:5"
    target_platform: str = "instagram"
    language: str = "fr"


@dataclass
class StoryAnalysis:
    narrative_mode: str
    tone_keywords: list[str]
    visual_direction: str
    text_density: str
    preferred_template_tags: list[str]
    rationale: str


@dataclass
class LayoutZone:
    label: str
    x: float
    y: float
    w: float
    h: float
    priority: float


@dataclass
class ImageCandidate:
    path: str
    width: int
    height: int
    orientation: str
    image_type: str
    aesthetic_score: Optional[float]
    brisque_score: Optional[float]
    combined_score: Optional[float]
    important_zones: list[LayoutZone]
    crop_flexibility: str
    crop_possible: bool
    can_be_primary: bool
    layout_compatibilities: list[str]
    faces_count: int
    background_interest_score: float
    source_candidate: CuratorImageCandidate = field(repr=False)

    @property
    def aspect_ratio(self):
        return self.width / max(self.height, 1)


@dataclass
class Slot:
    slot_id: str
    role: str
    x: float
    y: float
    w: float
    h: float
    accepted_orientations: list[str] = field(default_factory=list)
    accepted_types: list[str] = field(default_factory=list)
    allow_overlap: bool = False
    allow_rotation: bool = False
    assigned_image_path: str = ""
    crop_box: Optional[tuple[int, int, int, int]] = None
    zoom: float = 1.0
    offset_x: float = 0.0
    offset_y: float = 0.0
    rotation: float = 0.0


@dataclass
class LayoutEvaluation:
    readability_score: float
    visual_balance_score: float
    text_space_score: float
    crop_quality_score: float
    safe_area_ok: bool
    accepted: bool
    notes: str


@dataclass
class Template:
    template_id: str
    name: str
    supported_image_counts: list[int]
    slots: list[Slot]
    text_zone: LayoutZone
    style_tags: list[str]
    allow_overlap: bool = False
    allow_rotation: bool = False
    rationale: str = ""
    score: float = 0.0
    evaluation: Optional[LayoutEvaluation] = None


@dataclass
class RenderedLayoutPreview:
    template_id: str
    preview_path: str
    canvas_width: int
    canvas_height: int
    summary: str


@dataclass
class TemplateDecision:
    template_id: str
    rationale: str


@dataclass
class TextOverlayDecision:
    should_render_text: bool
    display_text: str
    rationale: str


@dataclass
class LayoutState:
    story_request: StoryRequest
    image_directory: str
    output_dir: str = "story_layout_graph/previews"
    edit_request: str = ""
    story_analysis: Optional[StoryAnalysis] = None
    display_text: str = ""
    should_render_text: bool = False
    text_decision_reason: str = ""
    image_candidates: list[ImageCandidate] = field(default_factory=list)
    template_library: list[Template] = field(default_factory=list)
    compatible_templates: list[Template] = field(default_factory=list)
    scored_templates: list[Template] = field(default_factory=list)
    built_layouts: list[Template] = field(default_factory=list)
    base_previews: list[RenderedLayoutPreview] = field(default_factory=list)
    rendered_previews: list[RenderedLayoutPreview] = field(default_factory=list)
    layout_evaluation: Optional[LayoutEvaluation] = None
    selected_template: Optional[Template] = None
    selected_base_preview: Optional[RenderedLayoutPreview] = None
    selected_preview: Optional[RenderedLayoutPreview] = None
    selection_reason: str = ""


def ensure_request(value: StoryRequest | dict[str, Any]) -> StoryRequest:
    if isinstance(value, StoryRequest):
        return value
    return StoryRequest(**value)


def ensure_output_dir(path: str | Path | None) -> Path:
    output_dir = Path(path or "story_layout_graph/previews")
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir
