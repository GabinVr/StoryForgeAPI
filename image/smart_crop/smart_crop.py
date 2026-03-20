import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import ImageDraw

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from curator.loading import load_image_candidates
from curator.pipeline import get_top_images
from curator.resources import CuratorResources
from smart_crop.attention import (
    compose_attention_map,
    get_context_focus_box,
    get_faces,
    get_faces_map as build_faces_map,
    get_protected_boxes,
    get_saliency_map as build_saliency_map,
)
from smart_crop.crop import compute_best_crop, crop_candidate
from simul_api import api_simul


def draw_faces_on_image(image, faces):
    boxed = image.convert("RGB").copy()
    draw = ImageDraw.Draw(boxed)
    for face in faces:
        draw.rectangle(
            [face.x, face.y, face.x + face.w, face.y + face.h],
            outline="lime",
            width=3,
        )
    return boxed


def get_saliency_map(image, resources=None):
    resources = resources or CuratorResources()
    candidate = load_image_candidates(image_list=[image])[0]
    return build_saliency_map(candidate, resources)


def get_faces_map(image, resources=None):
    resources = resources or CuratorResources()
    candidate = load_image_candidates(image_list=[image])[0]
    faces_map = build_faces_map(candidate, resources)
    return faces_map, get_faces(candidate, resources)


def get_attention_map(image, resources=None):
    resources = resources or CuratorResources()
    candidate = load_image_candidates(image_list=[image])[0]
    return compose_attention_map(candidate, resources)


def crop_image(image, target_ratio=1.0, resources=None):
    resources = resources or CuratorResources()
    candidate = load_image_candidates(image_list=[image])[0]
    crop_candidate(candidate, target_ratio=target_ratio, resources=resources)
    return candidate.cropped_image, candidate.crop_box, candidate.attention_map


def get_body_protected_boxes(image, resources=None):
    resources = resources or CuratorResources()
    candidate = load_image_candidates(image_list=[image])[0]
    return get_protected_boxes(candidate, resources)


def get_context_focus(image, resources=None):
    resources = resources or CuratorResources()
    candidate = load_image_candidates(image_list=[image])[0]
    return get_context_focus_box(candidate, resources)


def plot_saliency_map(image, saliency_mask):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    ax1.imshow(image)
    ax1.set_title("Original Image")
    ax1.axis("off")
    ax2.imshow(saliency_mask, cmap="gray")
    ax2.set_title("Saliency Map")
    ax2.axis("off")
    plt.show()


def plot_faces_map(image, faces_mask, faces=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

    if faces:
        ax1.imshow(draw_faces_on_image(image, faces))
        ax1.set_title("Original Image + Face Boxes")
    else:
        ax1.imshow(image)
        ax1.set_title("Original Image")

    ax1.axis("off")

    if faces_mask is None:
        empty_mask = np.zeros((image.size[1], image.size[0]), dtype=np.uint8)
        ax2.imshow(empty_mask, cmap="gray")
        ax2.set_title("Faces Map (no face detected)")
    else:
        ax2.imshow(faces_mask, cmap="gray")
        ax2.set_title("Faces Map")

    ax2.axis("off")
    plt.show()


def plot_attention_and_crop(image, attention_map, crop_box):
    boxed = image.convert("RGB").copy()
    draw = ImageDraw.Draw(boxed)
    draw.rectangle(crop_box, outline="red", width=4)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    axes[1].imshow(attention_map, cmap="inferno")
    axes[1].set_title("Attention Map")
    axes[2].imshow(boxed)
    axes[2].set_title("Best Crop")

    for axis in axes:
        axis.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    resources = CuratorResources()
    # images = api_simul("smart_crop/data")
    images = api_simul("data")
    images = get_top_images(images, top_n=10, resources=resources)

    for image in images:
        saliency_mask = get_saliency_map(image, resources=resources)
        faces_mask, faces = get_faces_map(image, resources=resources)
        attention_map = get_attention_map(image, resources=resources)
        protected_boxes = get_body_protected_boxes(image, resources=resources)
        context_focus_box = get_context_focus(image, resources=resources)
        crop_box = compute_best_crop(
            image,
            target_ratio=1.0,
            attention_map=attention_map,
            protected_boxes=protected_boxes,
            focus_box=context_focus_box,
        )

        plot_saliency_map(image, saliency_mask)
        plot_faces_map(image, faces_mask, faces)
        plot_attention_and_crop(image, attention_map, crop_box)
