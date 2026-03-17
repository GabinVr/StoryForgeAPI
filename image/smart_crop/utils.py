from typing import Optional, Sequence

import numpy as np
from PIL import Image

from curator.entities import FaceBox


def normalize_array(array: np.ndarray):
    array = np.asarray(array, dtype=np.float32)
    if array.ndim == 3:
        array = array[..., 0]
    maximum = float(array.max()) if array.size else 0.0
    minimum = float(array.min()) if array.size else 0.0
    if maximum <= minimum:
        return np.zeros_like(array, dtype=np.float32)
    return (array - minimum) / (maximum - minimum)


def mask_to_array(mask: Optional[Image.Image], size: tuple[int, int]):
    width, height = size
    if mask is None:
        return np.zeros((height, width), dtype=np.float32)
    resized = mask.resize(size, Image.Resampling.BILINEAR)
    return normalize_array(np.array(resized, dtype=np.float32))


def center_weight_map(size: tuple[int, int]):
    width, height = size
    x = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    y = np.linspace(-1.0, 1.0, height, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(x, y)
    gaussian = np.exp(-2.5 * (grid_x**2 + grid_y**2))
    return normalize_array(gaussian)


def integral_image(values: np.ndarray):
    return values.cumsum(axis=0).cumsum(axis=1)


def rect_sum(integral: np.ndarray, left: int, top: int, right: int, bottom: int):
    total = integral[bottom - 1, right - 1]
    if left > 0:
        total -= integral[bottom - 1, left - 1]
    if top > 0:
        total -= integral[top - 1, right - 1]
    if left > 0 and top > 0:
        total += integral[top - 1, left - 1]
    return float(total)


def candidate_positions(preferred: int, max_start: int, step: int):
    if max_start <= 0:
        return [0]
    positions = {0, max_start, max(0, min(preferred, max_start))}
    for offset in range(-6, 7):
        positions.add(max(0, min(preferred + offset * step, max_start)))
    half_step = max(1, step // 2)
    for offset in range(-10, 11):
        positions.add(max(0, min(preferred + offset * half_step, max_start)))
    for value in range(0, max_start + 1, half_step):
        positions.add(value)
    return sorted(positions)


def edge_attention_penalty(
    integral: np.ndarray,
    left: int,
    top: int,
    right: int,
    bottom: int,
    band_x: int,
    band_y: int,
    total_attention: float,
):
    penalty = 0.0

    if right - left < integral.shape[1]:
        left_band = rect_sum(integral, left, top, min(right, left + band_x), bottom)
        right_band = rect_sum(integral, max(left, right - band_x), top, right, bottom)
        penalty += left_band + right_band

    if bottom - top < integral.shape[0]:
        top_band = rect_sum(integral, left, top, right, min(bottom, top + band_y))
        bottom_band = rect_sum(integral, left, max(top, bottom - band_y), right, bottom)
        penalty += top_band + bottom_band

    return penalty / max(total_attention, 1e-8)


def protected_bounds(protected_boxes: Optional[Sequence[FaceBox]]):
    if not protected_boxes:
        return None
    left = min(box.x for box in protected_boxes)
    top = min(box.y for box in protected_boxes)
    right = max(box.x + box.w for box in protected_boxes)
    bottom = max(box.y + box.h for box in protected_boxes)
    return left, top, right, bottom


def contains_protected_bounds(
    crop_box: tuple[int, int, int, int],
    required_bounds: Optional[tuple[int, int, int, int]],
):
    if required_bounds is None:
        return True
    left, top, right, bottom = crop_box
    req_left, req_top, req_right, req_bottom = required_bounds
    return left <= req_left and top <= req_top and right >= req_right and bottom >= req_bottom


def safe_fallback_crop(image_size: tuple[int, int]):
    width, height = image_size
    return (0, 0, width, height)


def expand_face_to_body_box(face: FaceBox, image_size: tuple[int, int]):
    image_width, image_height = image_size
    left = max(0, int(round(face.x - 0.85 * face.w)))
    top = max(0, int(round(face.y - 0.35 * face.h)))
    right = min(image_width, int(round(face.x + face.w + 0.85 * face.w)))
    bottom = min(image_height, int(round(face.y + face.h + 3.40 * face.h)))
    return FaceBox(
        x=left,
        y=top,
        w=max(1, right - left),
        h=max(1, bottom - top),
        area=max(1, (right - left) * (bottom - top)),
    )


def expand_bounds_to_box(
    left: int,
    top: int,
    right: int,
    bottom: int,
    image_size: tuple[int, int],
    expand_x: float,
    expand_y: float,
):
    image_width, image_height = image_size
    width = max(1, right - left)
    height = max(1, bottom - top)
    pad_x = int(round(width * expand_x))
    pad_y = int(round(height * expand_y))

    new_left = max(0, left - pad_x)
    new_top = max(0, top - pad_y)
    new_right = min(image_width, right + pad_x)
    new_bottom = min(image_height, bottom + pad_y)

    return FaceBox(
        x=new_left,
        y=new_top,
        w=max(1, new_right - new_left),
        h=max(1, new_bottom - new_top),
        area=max(1, (new_right - new_left) * (new_bottom - new_top)),
    )


def box_to_bounds(box: Optional[FaceBox]):
    if box is None:
        return None
    return (box.x, box.y, box.x + box.w, box.y + box.h)


def merge_bounds(
    bounds1: Optional[tuple[int, int, int, int]],
    bounds2: Optional[tuple[int, int, int, int]],
):
    if bounds1 is None:
        return bounds2
    if bounds2 is None:
        return bounds1
    return (
        min(bounds1[0], bounds2[0]),
        min(bounds1[1], bounds2[1]),
        max(bounds1[2], bounds2[2]),
        max(bounds1[3], bounds2[3]),
    )


def fit_bounds_to_ratio(
    bounds: tuple[int, int, int, int],
    image_size: tuple[int, int],
    target_ratio: float,
):
    image_width, image_height = image_size
    left, top, right, bottom = bounds
    content_width = max(1, right - left)
    content_height = max(1, bottom - top)
    center_x = (left + right) / 2
    center_y = (top + bottom) / 2

    crop_width = content_width
    crop_height = content_height
    if crop_width / crop_height < target_ratio:
        crop_width = int(np.ceil(crop_height * target_ratio))
    else:
        crop_height = int(np.ceil(crop_width / target_ratio))

    crop_width = min(max(1, crop_width), image_width)
    crop_height = min(max(1, crop_height), image_height)
    if crop_width < content_width or crop_height < content_height:
        return None

    crop_left = int(round(center_x - crop_width / 2))
    crop_top = int(round(center_y - crop_height / 2))
    crop_left = min(max(0, crop_left), image_width - crop_width)
    crop_top = min(max(0, crop_top), image_height - crop_height)
    crop_right = crop_left + crop_width
    crop_bottom = crop_top + crop_height

    if crop_left > left:
        shift = crop_left - left
        crop_left = max(0, crop_left - shift)
        crop_right = crop_left + crop_width
    if crop_right < right:
        shift = right - crop_right
        crop_right = min(image_width, crop_right + shift)
        crop_left = crop_right - crop_width
    if crop_top > top:
        shift = crop_top - top
        crop_top = max(0, crop_top - shift)
        crop_bottom = crop_top + crop_height
    if crop_bottom < bottom:
        shift = bottom - crop_bottom
        crop_bottom = min(image_height, crop_bottom + shift)
        crop_top = crop_bottom - crop_height

    crop_box = (crop_left, crop_top, crop_right, crop_bottom)
    return crop_box if contains_protected_bounds(crop_box, bounds) else None
