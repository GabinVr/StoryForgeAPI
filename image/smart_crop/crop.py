from typing import Optional, Sequence

import numpy as np
from PIL import Image

from curator.config import CROP_MIN_SCALE, CROP_SCALE_SAMPLES, DEFAULT_TARGET_RATIO
from curator.entities import FaceBox, ImageCandidate
from curator.resources import CuratorResources
from smart_crop.attention import compose_attention_map, get_context_focus_box, get_protected_boxes
from smart_crop.utils import (
    box_to_bounds,
    candidate_positions,
    center_weight_map,
    contains_protected_bounds,
    edge_attention_penalty,
    fit_bounds_to_ratio,
    integral_image,
    mask_to_array,
    merge_bounds,
    protected_bounds,
    rect_sum,
    safe_fallback_crop,
)


def _search_best_crop(
    image_size: tuple[int, int],
    target_ratio: float,
    attention: np.ndarray,
    required_bounds: Optional[tuple[int, int, int, int]],
):
    width, height = image_size
    total_attention = float(attention.sum())
    if total_attention <= 0:
        return (0, 0, width, height)

    grid_y, grid_x = np.indices((height, width))
    center_x = float((attention * grid_x).sum() / total_attention)
    center_y = float((attention * grid_y).sum() / total_attention)

    if width / height >= target_ratio:
        max_crop_height = height
        max_crop_width = min(width, int(round(height * target_ratio)))
    else:
        max_crop_width = width
        max_crop_height = min(height, int(round(width / target_ratio)))

    integral = integral_image(attention)
    image_area = float(width * height)
    band_x = max(3, width // 40)
    band_y = max(3, height // 40)
    best_score = float("-inf")
    best_box = (0, 0, width, height)

    for scale in np.linspace(1.0, CROP_MIN_SCALE, CROP_SCALE_SAMPLES):
        crop_width = max(1, int(round(max_crop_width * scale)))
        crop_height = max(1, int(round(crop_width / target_ratio)))
        if crop_height > height:
            crop_height = max(1, int(round(max_crop_height * scale)))
            crop_width = max(1, int(round(crop_height * target_ratio)))
        if crop_width > width or crop_height > height:
            continue

        max_left = width - crop_width
        max_top = height - crop_height
        preferred_left = int(round(center_x - crop_width / 2))
        preferred_top = int(round(center_y - crop_height / 2))
        step_x = max(1, crop_width // 12)
        step_y = max(1, crop_height // 12)

        for left in candidate_positions(preferred_left, max_left, step_x):
            right = left + crop_width
            for top in candidate_positions(preferred_top, max_top, step_y):
                bottom = top + crop_height
                crop_box = (left, top, right, bottom)
                if not contains_protected_bounds(crop_box, required_bounds):
                    continue

                attention_sum = rect_sum(integral, left, top, right, bottom)
                coverage = attention_sum / total_attention
                area_ratio = (crop_width * crop_height) / image_area
                edge_penalty = edge_attention_penalty(
                    integral,
                    left,
                    top,
                    right,
                    bottom,
                    band_x=band_x,
                    band_y=band_y,
                    total_attention=total_attention,
                )
                crop_center_x = left + crop_width / 2
                crop_center_y = top + crop_height / 2
                distance = np.hypot(
                    (crop_center_x - center_x) / max(width, 1),
                    (crop_center_y - center_y) / max(height, 1),
                )
                score = coverage + 0.24 * area_ratio - 0.06 * distance - 0.30 * edge_penalty
                if score > best_score:
                    best_score = score
                    best_box = crop_box

    return best_box if best_score != float("-inf") else None


def compute_best_crop(
    image: Image.Image,
    target_ratio: float,
    attention_map: Image.Image,
    protected_boxes: Optional[Sequence[FaceBox]] = None,
    focus_box: Optional[FaceBox] = None,
):
    if target_ratio <= 0:
        raise ValueError("target_ratio must be positive.")

    width, height = image.size
    if width == 0 or height == 0:
        raise ValueError("image size must be non-zero.")

    attention = mask_to_array(attention_map, image.size)
    if attention.max() <= 0:
        attention = center_weight_map(image.size)

    required_bounds = protected_bounds(protected_boxes)
    focus_bounds = box_to_bounds(focus_box)
    direct_bounds = merge_bounds(focus_bounds, required_bounds)
    if direct_bounds is not None:
        direct_crop = fit_bounds_to_ratio(direct_bounds, image.size, target_ratio)
        if direct_crop is not None:
            return direct_crop

    searched_crop = _search_best_crop(image.size, target_ratio, attention, required_bounds)
    if searched_crop is not None:
        return searched_crop

    if required_bounds is not None or focus_bounds is not None:
        print(
            "No crop matches the requested ratio without cutting protected content. "
            "Falling back to the full image."
        )
    return safe_fallback_crop(image.size)


def crop_candidate(
    candidate: ImageCandidate,
    target_ratio: float,
    resources: Optional[CuratorResources] = None,
):
    resources = resources or CuratorResources()
    attention_map = compose_attention_map(candidate, resources)
    candidate.crop_box = compute_best_crop(
        candidate.image,
        target_ratio,
        attention_map,
        protected_boxes=get_protected_boxes(candidate, resources),
        focus_box=get_context_focus_box(candidate, resources),
    )
    cropped = candidate.image.crop(candidate.crop_box)
    cropped.filename = candidate.filename
    candidate.cropped_image = cropped
    return candidate


def crop_candidates(
    candidates: Sequence[ImageCandidate],
    target_ratio: float = DEFAULT_TARGET_RATIO,
    resources: Optional[CuratorResources] = None,
):
    resources = resources or CuratorResources()
    return [crop_candidate(candidate, target_ratio, resources) for candidate in candidates]
