from dataclasses import replace
from pathlib import Path
import textwrap
from typing import Optional

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from curator.loading import load_image_candidates
from curator.resources import CuratorResources
from curator.scoring import compose_scores, deduplicate_candidates, score_candidates
from smart_crop.attention import (
    compose_attention_map,
    get_background_focus_box,
    get_context_focus_box,
    get_faces,
    get_protected_boxes,
    get_saliency_protected_box,
)
from smart_crop.crop import compute_best_crop
from smart_crop.utils import box_to_bounds
from story_layout_graph.models import (
    ImageCandidate,
    LayoutEvaluation,
    LayoutState,
    LayoutZone,
    RenderedLayoutPreview,
    Slot,
    StoryAnalysis,
    StoryRequest,
    Template,
)


def aspect_ratio_to_float(value: str) -> float:
    width, height = value.split(":")
    return int(width) / int(height)


def canvas_size_for_ratio(value: str) -> tuple[int, int]:
    if value == "9:16":
        return (1080, 1920)
    if value == "1:1":
        return (1080, 1080)
    return (1080, 1350)


def _load_font(size: int, bold: bool = False):
    candidates = ["DejaVuSans-Bold.ttf", "Arial Bold.ttf"] if bold else ["DejaVuSans.ttf", "Arial.ttf"]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _create_canvas_background(size: tuple[int, int]):
    width, height = size
    background = Image.new("RGBA", size, (250, 241, 231, 255))
    draw = ImageDraw.Draw(background)
    top = (252, 244, 234, 255)
    bottom = (224, 205, 190, 255)
    for y in range(height):
        ratio = y / max(height - 1, 1)
        color = tuple(int(top[index] * (1.0 - ratio) + bottom[index] * ratio) for index in range(4))
        draw.line((0, y, width, y), fill=color)

    accent = Image.new("RGBA", size, (0, 0, 0, 0))
    accent_draw = ImageDraw.Draw(accent)
    accent_draw.ellipse(
        (int(width * 0.48), int(height * -0.04), int(width * 1.04), int(height * 0.56)),
        fill=(244, 195, 168, 88),
    )
    accent_draw.ellipse(
        (int(width * -0.18), int(height * 0.54), int(width * 0.48), int(height * 1.10)),
        fill=(228, 170, 155, 72),
    )
    accent_draw.ellipse(
        (int(width * 0.12), int(height * 0.22), int(width * 0.78), int(height * 0.96)),
        fill=(255, 240, 225, 46),
    )
    return Image.alpha_composite(background, accent.filter(ImageFilter.GaussianBlur(58)))


def _rounded_mask(size: tuple[int, int], radius: int):
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, size[0], size[1]), radius=radius, fill=255)
    return mask


def _create_slot_card(image: Image.Image, width: int, height: int, radius: int):
    resized = image.convert("RGBA").resize((width, height), Image.Resampling.LANCZOS)
    card = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    mask = _rounded_mask((width, height), radius)
    card.paste(resized, (0, 0), mask)

    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    overlay_draw.rounded_rectangle((0, 0, width - 1, height - 1), radius=radius, outline=(255, 255, 255, 74), width=2)
    return Image.alpha_composite(card, overlay)


def _paste_slot_card(canvas: Image.Image, card: Image.Image, x: int, y: int, rotation: float):
    width, height = card.size
    shadow = Image.new("RGBA", (width + 30, height + 30), (0, 0, 0, 0))
    shadow_alpha = card.getchannel("A")
    shadow.paste((0, 0, 0, 96), (15, 15), shadow_alpha)
    shadow = shadow.filter(ImageFilter.GaussianBlur(22))

    if abs(rotation) > 0.01:
        card = card.rotate(rotation, expand=True, resample=Image.Resampling.BICUBIC)
        shadow = shadow.rotate(rotation, expand=True, resample=Image.Resampling.BICUBIC)

    offset_x = x - (card.size[0] - width) // 2
    offset_y = y - (card.size[1] - height) // 2
    shadow_offset_x = x - (shadow.size[0] - width) // 2
    shadow_offset_y = y - (shadow.size[1] - height) // 2

    canvas.alpha_composite(shadow, (shadow_offset_x, shadow_offset_y))
    canvas.alpha_composite(card, (offset_x, offset_y))


def _wrap_text_for_box(draw: ImageDraw.ImageDraw, text: str, font, max_width: int, max_lines: int):
    words = text.replace("\n", " \n ").split()
    lines: list[str] = []
    current = ""
    truncated = False
    for word in words:
        if word == "\n":
            if current.strip():
                lines.append(current.strip())
            current = ""
            continue
        candidate = word if not current else f"{current} {word}"
        if draw.textlength(candidate, font=font) <= max_width:
            current = candidate
            continue
        if current:
            lines.append(current.strip())
            current = word
        else:
            font_size = getattr(font, "size", 18)
            broken = textwrap.wrap(word, width=max(4, max_width // max(font_size // 2, 8)))
            lines.extend(broken[:-1])
            current = broken[-1]
        if len(lines) >= max_lines:
            truncated = True
            break

    if current.strip() and len(lines) < max_lines:
        lines.append(current.strip())
    elif current.strip():
        truncated = True

    if len(lines) > max_lines:
        lines = lines[:max_lines]
        truncated = True
    if lines and len(lines) == max_lines and truncated:
        while draw.textlength(lines[-1] + "…", font=font) > max_width and len(lines[-1]) > 3:
            lines[-1] = lines[-1][:-1]
        if not lines[-1].endswith("…"):
            lines[-1] += "…"
    return lines or [text[:40]]


def _draw_text_overlay(canvas: Image.Image, bounds: tuple[int, int, int, int], display_text: str):
    left, top, right, bottom = bounds
    width = max(1, right - left)
    height = max(1, bottom - top)
    radius = min(34, max(18, width // 12))

    region = canvas.crop(bounds).filter(ImageFilter.GaussianBlur(18))
    tint = Image.new("RGBA", (width, height), (20, 18, 18, 0))
    tint_draw = ImageDraw.Draw(tint)
    for y in range(height):
        alpha = int(168 - 58 * (y / max(height - 1, 1)))
        tint_draw.line((0, y, width, y), fill=(28, 25, 24, alpha))
    region = Image.alpha_composite(region, tint)

    shadow = Image.new("RGBA", (width + 24, height + 24), (0, 0, 0, 0))
    shadow_mask = _rounded_mask((width, height), radius)
    shadow.paste((0, 0, 0, 86), (12, 12), shadow_mask)
    shadow = shadow.filter(ImageFilter.GaussianBlur(20))
    canvas.alpha_composite(shadow, (left - 12, top - 10))
    canvas.paste(region, (left, top), _rounded_mask((width, height), radius))

    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    overlay_draw.rounded_rectangle(bounds, radius=radius, outline=(255, 255, 255, 70), width=2)
    accent_width = max(54, width // 7)
    overlay_draw.rounded_rectangle(
        (left + 24, top + 22, left + 24 + accent_width, top + 28),
        radius=3,
        fill=(255, 216, 186, 210),
    )

    font_size = max(28, min(52, height // 4))
    font = _load_font(font_size, bold=True)
    draw = ImageDraw.Draw(overlay)
    text_lines = _wrap_text_for_box(draw, display_text.strip() or "Instant choisi", font, width - 48, max_lines=3)
    line_height = int(font_size * 1.15)
    text_y = top + 44
    for line in text_lines:
        draw.text((left + 24, text_y), line, font=font, fill=(252, 248, 242, 255))
        text_y += line_height

    canvas.alpha_composite(overlay)


def _normalize_box(bounds: tuple[int, int, int, int] | None, size: tuple[int, int], label: str, priority: float):
    if bounds is None:
        return None
    width, height = size
    left, top, right, bottom = bounds
    return LayoutZone(
        label=label,
        x=left / width,
        y=top / height,
        w=(right - left) / width,
        h=(bottom - top) / height,
        priority=priority,
    )


def _orientation(width: int, height: int):
    if width > height * 1.15:
        return "landscape"
    if height > width * 1.15:
        return "portrait"
    return "square"


def _infer_image_type(
    faces_count: int,
    background_interest_score: float,
    protected_ratio: float,
    orientation: str,
):
    if faces_count >= 3:
        return "groupe"
    if faces_count >= 1:
        return "portrait"
    if background_interest_score >= 0.22 and orientation == "landscape":
        return "paysage"
    if protected_ratio <= 0.20:
        return "detail"
    return "editorial"


def _crop_flexibility(protected_ratio: float, faces_count: int, background_interest_score: float):
    if faces_count >= 3 or protected_ratio >= 0.55:
        return "low"
    if faces_count >= 1 or protected_ratio >= 0.32 or background_interest_score >= 0.28:
        return "medium"
    return "high"


def _template_slot_area(slot: Slot):
    return slot.w * slot.h


def _match_slot(slot: Slot, image: ImageCandidate):
    score = 0.0
    if slot.role == "primary" and image.can_be_primary:
        score += 2.5
    if not slot.accepted_orientations or image.orientation in slot.accepted_orientations:
        score += 1.5
    if not slot.accepted_types or image.image_type in slot.accepted_types:
        score += 1.2
    if image.crop_flexibility == "high":
        score += 1.0
    elif image.crop_flexibility == "medium":
        score += 0.5
    score += float(image.combined_score or 0.0)
    return score


def _text_area(zone: LayoutZone):
    return zone.w * zone.h


def _estimate_crop_quality(image: ImageCandidate, slot: Slot):
    score = 0.45
    if image.orientation == "landscape" and slot.w >= slot.h:
        score += 0.25
    if image.orientation == "portrait" and slot.h > slot.w:
        score += 0.25
    if image.crop_flexibility == "high":
        score += 0.20
    elif image.crop_flexibility == "medium":
        score += 0.10
    if image.image_type == "paysage" and slot.role == "primary":
        score += 0.10
    return min(score, 1.0)


def analyze_images(
    image_directory: str,
    max_images: int,
    resources: Optional[CuratorResources] = None,
) -> list[ImageCandidate]:
    resources = resources or CuratorResources()
    curator_candidates = load_image_candidates(directory_path=image_directory)
    if not curator_candidates:
        return []

    score_candidates(curator_candidates, resources)

    filtered_candidates = curator_candidates
    if len(filtered_candidates) > 2:
        filtered_candidates = deduplicate_candidates(
            filtered_candidates,
            resources=resources,
            min_candidates=min(max_images, len(filtered_candidates)),
        )

    if len(filtered_candidates) <= 2:
        selected_curator = filtered_candidates
        final_scores = {candidate.filename: candidate.combined_score or 0.0 for candidate in selected_curator}
    else:
        _, _, composed_scores = compose_scores(
            filtered_candidates,
            min_candidates=min(max_images, len(filtered_candidates)),
        )
        ranked_paths = [
            path
            for path, _score in sorted(composed_scores.items(), key=lambda item: item[1], reverse=True)
        ]
        keep_paths = set(ranked_paths[:max_images])
        selected_curator = [candidate for candidate in filtered_candidates if candidate.filename in keep_paths]
        final_scores = {candidate.filename: composed_scores.get(candidate.filename, candidate.combined_score or 0.0) for candidate in selected_curator}

    analyzed: list[ImageCandidate] = []
    for candidate in selected_curator:
        width, height = candidate.image.size
        faces = get_faces(candidate, resources)
        protected_boxes = get_protected_boxes(candidate, resources)
        saliency_box = get_saliency_protected_box(candidate, resources)
        background_box = get_background_focus_box(candidate, resources)
        context_box = get_context_focus_box(candidate, resources)
        compose_attention_map(candidate, resources)

        protected_area = sum(box.area for box in protected_boxes)
        protected_ratio = protected_area / max(1, width * height)
        orientation = _orientation(width, height)
        image_type = _infer_image_type(len(faces), candidate.background_interest_score, protected_ratio, orientation)
        crop_flexibility = _crop_flexibility(protected_ratio, len(faces), candidate.background_interest_score)
        crop_possible = crop_flexibility != "low" or image_type in {"paysage", "editorial"}
        can_be_primary = (
            (candidate.combined_score or 0.0) >= 0.35
            and crop_possible
            and orientation in {"portrait", "landscape"}
        )

        important_zones: list[LayoutZone] = []
        for zone in [
            _normalize_box(box_to_bounds(saliency_box), candidate.image.size, "saliency_focus", 1.0),
            _normalize_box(box_to_bounds(context_box), candidate.image.size, "context_focus", 0.9),
            _normalize_box(box_to_bounds(background_box), candidate.image.size, "background_context", 0.75),
        ]:
            if zone is not None:
                important_zones.append(zone)

        for face_index, face in enumerate(faces[:3], start=1):
            face_zone = _normalize_box(box_to_bounds(face), candidate.image.size, f"face_{face_index}", 1.0)
            if face_zone is not None:
                important_zones.append(face_zone)

        layout_compatibilities: list[str] = []
        if orientation == "portrait":
            layout_compatibilities.extend(["hero", "editorial", "text-first"])
        if orientation == "landscape":
            layout_compatibilities.extend(["context", "immersive", "background"])
        if image_type == "groupe":
            layout_compatibilities.extend(["balanced", "grid"])
        if crop_flexibility == "high":
            layout_compatibilities.append("dynamic")
        if candidate.background_interest_score >= 0.18:
            layout_compatibilities.append("context")

        analyzed.append(
            ImageCandidate(
                path=candidate.filename,
                width=width,
                height=height,
                orientation=orientation,
                image_type=image_type,
                aesthetic_score=candidate.aesthetic_score,
                brisque_score=candidate.brisque_score,
                combined_score=final_scores.get(candidate.filename, candidate.combined_score or 0.0),
                important_zones=important_zones,
                crop_flexibility=crop_flexibility,
                crop_possible=crop_possible,
                can_be_primary=can_be_primary,
                layout_compatibilities=sorted(set(layout_compatibilities)),
                faces_count=len(faces),
                background_interest_score=candidate.background_interest_score,
                source_candidate=candidate,
            )
        )

    analyzed.sort(key=lambda image: image.combined_score or 0.0, reverse=True)
    return analyzed


def build_template_library() -> list[Template]:
    return [
        Template(
            template_id="hero-single",
            name="Hero Soft Overlay",
            supported_image_counts=[1],
            slots=[
                Slot(
                    slot_id="hero",
                    role="primary",
                    x=0.04,
                    y=0.04,
                    w=0.92,
                    h=0.76,
                    accepted_orientations=["portrait", "landscape"],
                    accepted_types=["portrait", "paysage", "editorial"],
                )
            ],
            text_zone=LayoutZone("text", 0.07, 0.71, 0.54, 0.15, 1.0),
            style_tags=["hero", "clean", "text-first", "smooth", "instagram"],
            rationale="Grand visuel avec bloc texte intégré au bas de l’image.",
        ),
        Template(
            template_id="editorial-duo-smooth",
            name="Editorial Duo Smooth",
            supported_image_counts=[2],
            slots=[
                Slot("main", "primary", 0.05, 0.05, 0.58, 0.78, ["portrait", "landscape"], ["portrait", "groupe", "editorial"]),
                Slot("support", "secondary", 0.65, 0.12, 0.24, 0.30, ["portrait", "landscape"], ["portrait", "detail", "paysage"], True, False),
            ],
            text_zone=LayoutZone("text", 0.62, 0.54, 0.28, 0.22, 1.0),
            style_tags=["editorial", "balanced", "story", "smooth", "instagram"],
            allow_overlap=True,
            rationale="Principal fort, support flottant et copy douce sur le côté.",
        ),
        Template(
            template_id="context-hero",
            name="Context Hero Smooth",
            supported_image_counts=[1, 2],
            slots=[
                Slot("main", "primary", 0.03, 0.03, 0.94, 0.74, ["landscape", "portrait"], ["paysage", "portrait", "editorial"]),
                Slot("support", "secondary", 0.72, 0.72, 0.19, 0.14, ["portrait", "landscape"], ["detail", "portrait", "groupe"], True, False),
            ],
            text_zone=LayoutZone("text", 0.07, 0.70, 0.48, 0.15, 1.0),
            style_tags=["hero", "immersive", "context", "smooth", "instagram"],
            allow_overlap=True,
            rationale="Composition immersive qui garde le paysage et une copy discrète.",
        ),
        Template(
            template_id="balanced-mosaic",
            name="Balanced Mosaic",
            supported_image_counts=[3, 4],
            slots=[
                Slot("main", "primary", 0.05, 0.05, 0.55, 0.56, ["portrait", "landscape"], ["portrait", "groupe", "editorial"]),
                Slot("secondary-a", "secondary", 0.65, 0.07, 0.24, 0.22, ["portrait", "landscape"], ["portrait", "detail", "paysage"]),
                Slot("secondary-b", "secondary", 0.65, 0.35, 0.24, 0.22, ["portrait", "landscape"], ["portrait", "detail", "paysage"]),
                Slot("footer", "secondary", 0.08, 0.68, 0.80, 0.15, ["landscape", "portrait"], ["paysage", "groupe", "editorial"]),
            ],
            text_zone=LayoutZone("text", 0.54, 0.70, 0.34, 0.14, 1.0),
            style_tags=["balanced", "grid", "story", "smooth", "instagram"],
            rationale="Mosaïque respirante avec hiérarchie claire et rendu plus soft.",
        ),
        Template(
            template_id="dynamic-collage",
            name="Dynamic Collage Smooth",
            supported_image_counts=[3, 4, 5],
            slots=[
                Slot("main", "primary", 0.05, 0.05, 0.54, 0.60, ["portrait", "landscape"], ["portrait", "editorial", "groupe"], True, True),
                Slot("secondary-a", "secondary", 0.62, 0.08, 0.26, 0.22, ["portrait", "landscape"], ["portrait", "detail", "paysage"], True, True),
                Slot("secondary-b", "secondary", 0.60, 0.34, 0.28, 0.20, ["portrait", "landscape"], ["portrait", "detail", "paysage"], True, True),
                Slot("secondary-c", "secondary", 0.14, 0.68, 0.30, 0.16, ["portrait", "landscape"], ["detail", "portrait", "editorial"], True, True),
            ],
            text_zone=LayoutZone("text", 0.50, 0.68, 0.34, 0.17, 1.0),
            style_tags=["dynamic", "collage", "magazine", "smooth", "instagram"],
            allow_overlap=True,
            allow_rotation=True,
            rationale="Collage plus expressif mais avec coins arrondis et respiration type story.",
        ),
    ]


def filter_compatible_templates(
    templates: list[Template],
    image_candidates: list[ImageCandidate],
    story_analysis: Optional[StoryAnalysis],
    story_request: StoryRequest,
) -> list[Template]:
    if not image_candidates:
        return []

    image_count = len(image_candidates)
    primary = image_candidates[0]
    filtered: list[Template] = []

    for template in templates:
        if image_count not in template.supported_image_counts:
            continue
        if story_request.text_importance.lower() in {"high", "forte", "important"} and _text_area(template.text_zone) < 0.11:
            continue
        if primary.orientation not in template.slots[0].accepted_orientations and template.slots[0].accepted_orientations:
            continue
        if primary.image_type == "groupe" and "dynamic" in template.style_tags and image_count <= 3:
            continue
        if primary.image_type == "paysage" and "context" not in template.style_tags and primary.background_interest_score >= 0.20:
            continue
        if story_analysis is not None and story_analysis.text_density == "high" and template.allow_overlap:
            continue
        filtered.append(replace(template, slots=[replace(slot) for slot in template.slots]))

    return filtered or [replace(template, slots=[replace(slot) for slot in template.slots]) for template in templates]


def suggest_templates(layout_state: LayoutState) -> list[Template]:
    layout_state.template_library = build_template_library()
    layout_state.compatible_templates = filter_compatible_templates(
        templates=layout_state.template_library,
        image_candidates=layout_state.image_candidates,
        story_analysis=layout_state.story_analysis,
        story_request=layout_state.story_request,
    )
    return layout_state.compatible_templates


def score_templates(layout_state: LayoutState) -> list[Template]:
    scored: list[Template] = []
    story_analysis = layout_state.story_analysis
    preferred_tags = set(story_analysis.preferred_template_tags if story_analysis else [])

    for template in layout_state.compatible_templates:
        template_score = 0.0
        fill_ratio = sum(_template_slot_area(slot) for slot in template.slots)
        visual_balance = max(0.0, 1.0 - abs(fill_ratio - 0.78))
        text_space = min(1.0, _text_area(template.text_zone) * 8.0)
        crop_quality = 0.0

        if layout_state.image_candidates:
            primary_candidates = sorted(
                layout_state.image_candidates,
                key=lambda image: _match_slot(template.slots[0], image),
                reverse=True,
            )
            if primary_candidates:
                primary = primary_candidates[0]
                template_score += _match_slot(template.slots[0], primary)
                if primary.image_type == "paysage" and "context" in template.style_tags:
                    template_score += 1.5
                if primary.image_type == "groupe" and "balanced" in template.style_tags:
                    template_score += 1.0
                crop_quality += _estimate_crop_quality(primary, template.slots[0])

        for slot_index, slot in enumerate(template.slots[1:], start=1):
            if slot_index >= len(layout_state.image_candidates):
                break
            crop_quality += _estimate_crop_quality(layout_state.image_candidates[slot_index], slot)

        crop_quality = crop_quality / max(1, min(len(template.slots), len(layout_state.image_candidates)))
        template_score += 1.6 * visual_balance
        template_score += 2.2 * text_space
        template_score += 2.0 * crop_quality
        template_score += 0.8 * len(preferred_tags & set(template.style_tags))

        if story_analysis and story_analysis.narrative_mode == "image-led" and "hero" in template.style_tags:
            template_score += 1.2
        if story_analysis and story_analysis.narrative_mode == "text-led" and _text_area(template.text_zone) >= 0.14:
            template_score += 1.2

        scored.append(replace(template, score=template_score))

    layout_state.scored_templates = sorted(scored, key=lambda template: template.score, reverse=True)
    return layout_state.scored_templates


def assign_images_to_slots(template: Template, image_candidates: list[ImageCandidate]) -> Template:
    assigned = replace(template, slots=[replace(slot) for slot in template.slots])
    used_paths: set[str] = set()

    primary_candidates = sorted(
        image_candidates,
        key=lambda image: (_match_slot(assigned.slots[0], image), image.combined_score or 0.0),
        reverse=True,
    )

    for slot in assigned.slots:
        slot_candidates = sorted(
            [image for image in image_candidates if image.path not in used_paths] or image_candidates,
            key=lambda image: (_match_slot(slot, image), image.combined_score or 0.0),
            reverse=True,
        )
        chosen = primary_candidates[0] if slot.role == "primary" and primary_candidates else slot_candidates[0]
        if slot.role != "primary":
            chosen = slot_candidates[0]
        slot.assigned_image_path = chosen.path
        used_paths.add(chosen.path)

    return assigned


def _slot_target_ratio(slot: Slot, story_request: StoryRequest):
    canvas_width, canvas_height = canvas_size_for_ratio(story_request.target_ratio)
    slot_width = max(1, int(slot.w * canvas_width))
    slot_height = max(1, int(slot.h * canvas_height))
    return slot_width / max(slot_height, 1)


def adapt_images_to_slots(
    template: Template,
    image_candidates: list[ImageCandidate],
    story_request: StoryRequest,
    resources: Optional[CuratorResources] = None,
) -> Template:
    resources = resources or CuratorResources()
    adapted = replace(template, slots=[replace(slot) for slot in template.slots])
    by_path = {image.path: image for image in image_candidates}

    for slot_index, slot in enumerate(adapted.slots):
        image_candidate = by_path[slot.assigned_image_path]
        target_ratio = _slot_target_ratio(slot, story_request)
        attention_map = compose_attention_map(image_candidate.source_candidate, resources)
        crop_box = compute_best_crop(
            image=image_candidate.source_candidate.image,
            target_ratio=target_ratio,
            attention_map=attention_map,
            protected_boxes=get_protected_boxes(image_candidate.source_candidate, resources),
            focus_box=get_context_focus_box(image_candidate.source_candidate, resources),
        )
        image_candidate.source_candidate.crop_box = crop_box
        image_candidate.source_candidate.cropped_image = image_candidate.source_candidate.image.crop(crop_box)
        image_candidate.source_candidate.cropped_image.filename = image_candidate.path

        adapted.slots[slot_index] = replace(
            slot,
            crop_box=crop_box,
            zoom=1.0 if image_candidate.crop_flexibility != "low" else 0.95,
            offset_x=0.0,
            offset_y=0.0,
            rotation=(-2.5 if slot_index % 2 == 0 else 2.5) if adapted.allow_rotation and slot.allow_rotation and slot_index > 0 else 0.0,
        )

    return adapted


def build_layout(
    layout_state: LayoutState,
    resources: Optional[CuratorResources] = None,
    max_candidates: int = 3,
) -> list[Template]:
    resources = resources or CuratorResources()
    built_layouts: list[Template] = []
    for template in layout_state.scored_templates[:max_candidates]:
        assigned = assign_images_to_slots(template, layout_state.image_candidates)
        built_layout = adapt_images_to_slots(
            assigned,
            image_candidates=layout_state.image_candidates,
            story_request=layout_state.story_request,
            resources=resources,
        )
        built_layouts.append(built_layout)

    layout_state.built_layouts = built_layouts
    return built_layouts


def render_layout_preview(
    layout: Template,
    image_candidates: list[ImageCandidate],
    story_request: StoryRequest,
    display_text: str,
    output_dir: str | Path,
    resources: Optional[CuratorResources] = None,
) -> RenderedLayoutPreview:
    del resources
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    canvas_width, canvas_height = canvas_size_for_ratio(story_request.target_ratio)
    canvas = _create_canvas_background((canvas_width, canvas_height))
    draw = ImageDraw.Draw(canvas)
    safe_margin = int(canvas_width * 0.05)
    by_path = {image.path: image for image in image_candidates}

    for slot in layout.slots:
        image_candidate = by_path[slot.assigned_image_path]
        cropped = image_candidate.source_candidate.cropped_image or image_candidate.source_candidate.image
        slot_width = max(1, int(slot.w * canvas_width))
        slot_height = max(1, int(slot.h * canvas_height))
        paste_x = int(slot.x * canvas_width)
        paste_y = int(slot.y * canvas_height)
        radius = max(20, min(36, min(slot_width, slot_height) // 9))
        card = _create_slot_card(cropped, slot_width, slot_height, radius)
        _paste_slot_card(canvas, card, paste_x, paste_y, slot.rotation)

    text_bounds = (
        int(layout.text_zone.x * canvas_width),
        int(layout.text_zone.y * canvas_height),
        int((layout.text_zone.x + layout.text_zone.w) * canvas_width),
        int((layout.text_zone.y + layout.text_zone.h) * canvas_height),
    )
    if display_text.strip():
        _draw_text_overlay(canvas, text_bounds, display_text)
    draw.rectangle(
        (safe_margin, safe_margin, canvas_width - safe_margin, canvas_height - safe_margin),
        outline=(255, 255, 255, 82),
        width=2,
    )

    preview_path = output_dir / f"{layout.template_id}.png"
    canvas.convert("RGB").save(preview_path)
    return RenderedLayoutPreview(
        template_id=layout.template_id,
        preview_path=str(preview_path),
        canvas_width=canvas_width,
        canvas_height=canvas_height,
        summary=layout.rationale,
    )


def evaluate_layout(layout: Template, story_request: StoryRequest, display_text: str = "") -> LayoutEvaluation:
    text_space_score = min(1.0, _text_area(layout.text_zone) * 8.0)
    fill_ratio = sum(_template_slot_area(slot) for slot in layout.slots)
    visual_balance_score = max(0.0, 1.0 - abs(fill_ratio - 0.80))
    crop_quality_score = 0.0
    for slot in layout.slots:
        crop_quality_score += 0.85 if slot.crop_box is not None else 0.40
        if slot.rotation and not layout.allow_rotation:
            crop_quality_score -= 0.10
    crop_quality_score /= max(1, len(layout.slots))

    text_importance = story_request.text_importance.lower()
    text_length_penalty = min(0.22, max(0.0, (len(display_text.strip()) - 80) / 240.0))
    readability_score = min(
        1.0,
        0.35
        + 0.45 * text_space_score
        + (0.20 if text_importance in {"high", "forte", "important"} else 0.10),
    )
    readability_score = max(0.0, readability_score - text_length_penalty)
    safe_area_ok = (
        layout.text_zone.x >= 0.05
        and layout.text_zone.y >= 0.05
        and layout.text_zone.x + layout.text_zone.w <= 0.95
        and layout.text_zone.y + layout.text_zone.h <= 0.95
    )
    accepted = (
        safe_area_ok
        and readability_score >= 0.58
        and visual_balance_score >= 0.52
        and crop_quality_score >= 0.55
    )
    notes = (
        f"readability={readability_score:.2f}, text_space={text_space_score:.2f}, "
        f"balance={visual_balance_score:.2f}, crop_quality={crop_quality_score:.2f}, safe_area_ok={safe_area_ok}"
    )
    return LayoutEvaluation(
        readability_score=readability_score,
        visual_balance_score=visual_balance_score,
        text_space_score=text_space_score,
        crop_quality_score=crop_quality_score,
        safe_area_ok=safe_area_ok,
        accepted=accepted,
        notes=notes,
    )


def render_layout_preview_candidates(
    layouts: list[Template],
    image_candidates: list[ImageCandidate],
    story_request: StoryRequest,
    display_text: str,
    output_dir: str | Path,
    resources: Optional[CuratorResources] = None,
) -> list[RenderedLayoutPreview]:
    return [
        render_layout_preview(
            layout=layout,
            image_candidates=image_candidates,
            story_request=story_request,
            display_text=display_text,
            output_dir=output_dir,
            resources=resources,
        )
        for layout in layouts
    ]


def edit_layout(template: Template, edit_request: str) -> Template:
    normalized = edit_request.lower().strip()
    updated = replace(template, slots=[replace(slot) for slot in template.slots], text_zone=replace(template.text_zone))

    if "changer de template" in normalized:
        updated.style_tags = sorted(set(updated.style_tags + ["manual-template-switch"]))
    if "changer l'image principale" in normalized and updated.slots:
        updated.slots[0] = replace(updated.slots[0], role="primary")
    if "texte en haut" in normalized:
        updated.text_zone = replace(updated.text_zone, y=0.06)
    if "déplacer le texte" in normalized or "deplacer le texte" in normalized:
        updated.text_zone = replace(updated.text_zone, x=min(0.70, updated.text_zone.x + 0.06))
    if "photo principale plus grande" in normalized and updated.slots:
        updated.slots[0] = replace(updated.slots[0], w=min(0.94, updated.slots[0].w + 0.06), h=min(0.82, updated.slots[0].h + 0.06))
    if "plus dynamique" in normalized:
        updated.allow_overlap = True
        updated.allow_rotation = True
        updated.style_tags = sorted(set(updated.style_tags + ["dynamic"]))
    if "plus sobre" in normalized or "moins chargé" in normalized:
        updated.allow_overlap = False
        updated.allow_rotation = False
        if len(updated.slots) > 2:
            updated.slots = updated.slots[:2]
    if "réduire le chevauchement" in normalized or "reduire le chevauchement" in normalized:
        updated.allow_overlap = False
    if "augmenter le chevauchement" in normalized:
        updated.allow_overlap = True
    return updated


LAYOUT_TOOLS = {
    "analyze_images": analyze_images,
    "suggest_templates": suggest_templates,
    "score_templates": score_templates,
    "build_layout": build_layout,
    "render_layout_preview": render_layout_preview,
    "edit_layout": edit_layout,
}
