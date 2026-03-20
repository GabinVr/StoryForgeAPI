from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from curator.config import (
    BACKGROUND_INTEREST_QUANTILE,
    BACKGROUND_INTEREST_THRESHOLD,
    SALIENCY_PROTECTION_FLOOR,
    SALIENCY_PROTECTION_QUANTILE,
)
from curator.entities import FaceBox, ImageCandidate
from curator.resources import CuratorResources
from smart_crop.utils import (
    box_to_bounds,
    center_weight_map,
    expand_bounds_to_box,
    expand_face_to_body_box,
    mask_to_array,
    normalize_array,
)


def get_saliency_map(candidate: ImageCandidate, resources: CuratorResources):
    if candidate.saliency_map is not None:
        return candidate.saliency_map

    transform, model = resources.get_saliency_bundle()
    original_size = candidate.image.size
    tensor = transform(candidate.image).unsqueeze(0).to(resources.device, dtype=resources.dtype)

    with torch.no_grad():
        outputs = model(tensor)
        result = outputs[-1] if isinstance(outputs, (list, tuple)) else outputs
        result = torch.sigmoid(result)
        result = F.interpolate(
            result,
            size=(original_size[1], original_size[0]),
            mode="bilinear",
            align_corners=False,
        )

    normalized = normalize_array(result.squeeze().cpu().float().numpy())
    candidate.saliency_map = Image.fromarray((normalized * 255).astype(np.uint8))
    return candidate.saliency_map


def get_faces(candidate: ImageCandidate, resources: CuratorResources):
    if candidate.faces_loaded:
        return candidate.faces

    detector = resources.get_face_detector()
    boxes, probs = detector.detect(candidate.image)

    count = len(probs) if probs is not None else 0
    print(f"Nombre de visages détectés : {count}")
    print(f"Probabilités de détection : {probs}")
    if boxes is None or probs is None:
        candidate.faces_loaded = True
        return []

    retained = []
    for box, prob in zip(boxes, probs):
        if prob < 0.90:
            print(f"Visage rejeté avec probabilité : {prob}")
            continue
        x_min, y_min, x_max, y_max = box
        width = max(0, int(x_max - x_min))
        height = max(0, int(y_max - y_min))
        retained.append(
            FaceBox(
                x=max(0, int(x_min)),
                y=max(0, int(y_min)),
                w=width,
                h=height,
                area=width * height,
            )
        )

    if not retained:
        print("Aucun visage retenu après filtrage.")
        candidate.faces_loaded = True
        return []

    max_area = max(face.area for face in retained)
    candidate.faces = [face for face in retained if face.area > 0.25 * max_area]
    candidate.faces_loaded = True
    print(f"Nombre de visages significatifs : {len(candidate.faces)}")
    return candidate.faces


def get_faces_map(candidate: ImageCandidate, resources: CuratorResources):
    if candidate.faces_map is not None:
        return candidate.faces_map

    faces = get_faces(candidate, resources)
    width, height = candidate.image.size
    mask = np.zeros((height, width), dtype=np.uint8)
    for face in faces:
        x_end = min(width, face.x + face.w)
        y_end = min(height, face.y + face.h)
        mask[face.y:y_end, face.x:x_end] = 255

    candidate.faces_map = Image.fromarray(mask)
    return candidate.faces_map


def get_saliency_protected_box(candidate: ImageCandidate, resources: CuratorResources):
    if candidate.saliency_box_loaded:
        return candidate.saliency_box

    saliency = mask_to_array(get_saliency_map(candidate, resources), candidate.image.size)
    non_zero = saliency[saliency > 0]
    if non_zero.size == 0:
        candidate.saliency_box_loaded = True
        return None

    threshold = max(
        SALIENCY_PROTECTION_FLOOR,
        float(np.percentile(non_zero, SALIENCY_PROTECTION_QUANTILE)),
    )
    ys, xs = np.where(saliency >= threshold)
    if xs.size == 0 or ys.size == 0:
        candidate.saliency_box_loaded = True
        return None

    candidate.saliency_box = expand_bounds_to_box(
        int(xs.min()),
        int(ys.min()),
        int(xs.max()) + 1,
        int(ys.max()) + 1,
        candidate.image.size,
        expand_x=0.10,
        expand_y=0.12,
    )
    candidate.saliency_box_loaded = True
    return candidate.saliency_box


def get_background_interest_map(candidate: ImageCandidate, resources: CuratorResources):
    if candidate.background_interest_map is not None:
        return candidate.background_interest_map

    saliency = mask_to_array(get_saliency_map(candidate, resources), candidate.image.size)
    background_mask = np.clip(1.0 - saliency, 0.0, 1.0)

    image_np = np.array(candidate.image.convert("RGB"))
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(image_np, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0

    laplacian = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    edges = cv2.Canny((gray * 255).astype(np.uint8), 80, 160).astype(np.float32) / 255.0
    saturation = hsv[..., 1]

    scenic_signal = normalize_array(0.50 * laplacian + 0.30 * edges + 0.20 * saturation)
    background_interest = background_mask * scenic_signal
    candidate.background_interest_map = Image.fromarray((background_interest * 255).astype(np.uint8))
    return candidate.background_interest_map


def get_background_focus_box(candidate: ImageCandidate, resources: CuratorResources):
    if candidate.background_focus_box_loaded:
        return candidate.background_focus_box

    interest = mask_to_array(get_background_interest_map(candidate, resources), candidate.image.size)
    positive = interest[interest > 0]
    if positive.size == 0:
        candidate.background_focus_box_loaded = True
        candidate.background_interest_score = 0.0
        return None

    top_values = positive[positive >= np.percentile(positive, BACKGROUND_INTEREST_QUANTILE)]
    candidate.background_interest_score = float(top_values.mean()) if top_values.size else 0.0
    if candidate.background_interest_score < BACKGROUND_INTEREST_THRESHOLD:
        candidate.background_focus_box_loaded = True
        return None

    threshold = float(np.percentile(positive, BACKGROUND_INTEREST_QUANTILE))
    ys, xs = np.where(interest >= threshold)
    if xs.size == 0 or ys.size == 0:
        candidate.background_focus_box_loaded = True
        return None

    candidate.background_focus_box = expand_bounds_to_box(
        int(xs.min()),
        int(ys.min()),
        int(xs.max()) + 1,
        int(ys.max()) + 1,
        candidate.image.size,
        expand_x=0.12,
        expand_y=0.14,
    )
    candidate.background_focus_box_loaded = True
    return candidate.background_focus_box


def get_context_focus_box(candidate: ImageCandidate, resources: CuratorResources):
    saliency_box = get_saliency_protected_box(candidate, resources)
    background_box = get_background_focus_box(candidate, resources)
    if saliency_box is None:
        return background_box
    if background_box is None:
        return saliency_box

    saliency_bounds = box_to_bounds(saliency_box)
    background_bounds = box_to_bounds(background_box)
    if saliency_bounds is None or background_bounds is None:
        return saliency_box

    context_strength = min(1.0, max(0.0, candidate.background_interest_score))
    left = int(round(saliency_bounds[0] - context_strength * 0.60 * max(0, saliency_bounds[0] - background_bounds[0])))
    top = int(round(saliency_bounds[1] - context_strength * 0.45 * max(0, saliency_bounds[1] - background_bounds[1])))
    right = int(round(saliency_bounds[2] + context_strength * 0.60 * max(0, background_bounds[2] - saliency_bounds[2])))
    bottom = int(round(saliency_bounds[3] + context_strength * 0.45 * max(0, background_bounds[3] - saliency_bounds[3])))

    return expand_bounds_to_box(left, top, right, bottom, candidate.image.size, expand_x=0.04, expand_y=0.05)


def get_protected_boxes(candidate: ImageCandidate, resources: CuratorResources):
    if candidate.protected_boxes_loaded:
        return candidate.protected_boxes

    protected_boxes = [expand_face_to_body_box(face, candidate.image.size) for face in get_faces(candidate, resources)]
    saliency_box = get_saliency_protected_box(candidate, resources)
    if saliency_box is not None:
        protected_boxes.append(saliency_box)
    candidate.protected_boxes = protected_boxes
    candidate.protected_boxes_loaded = True
    return candidate.protected_boxes


def get_protected_map(candidate: ImageCandidate, resources: CuratorResources):
    if candidate.protected_map is not None:
        return candidate.protected_map

    protected_boxes = get_protected_boxes(candidate, resources)
    width, height = candidate.image.size
    mask = np.zeros((height, width), dtype=np.uint8)
    for box in protected_boxes:
        x_end = min(width, box.x + box.w)
        y_end = min(height, box.y + box.h)
        mask[box.y:y_end, box.x:x_end] = 255

    candidate.protected_map = Image.fromarray(mask)
    return candidate.protected_map


def compose_attention_map(candidate: ImageCandidate, resources: Optional[CuratorResources] = None):
    if candidate.attention_map is not None:
        return candidate.attention_map

    resources = resources or CuratorResources()
    saliency = mask_to_array(get_saliency_map(candidate, resources), candidate.image.size)
    faces = mask_to_array(get_faces_map(candidate, resources), candidate.image.size)
    protected = mask_to_array(get_protected_map(candidate, resources), candidate.image.size)
    background = mask_to_array(get_background_interest_map(candidate, resources), candidate.image.size)
    center = center_weight_map(candidate.image.size)

    attention = 0.42 * saliency + 0.12 * faces + 0.14 * protected + 0.22 * background + 0.10 * center
    if protected.max() > 0:
        attention = np.maximum(attention, 0.45 * saliency + 0.25 * protected + 0.30 * background)
    elif faces.max() > 0:
        attention = np.maximum(attention, 0.47 * saliency + 0.23 * faces + 0.30 * background)
    elif background.max() > 0:
        attention = np.maximum(attention, 0.58 * saliency + 0.42 * background)

    attention = normalize_array(attention)
    candidate.attention_map = Image.fromarray((attention * 255).astype(np.uint8))
    return candidate.attention_map
