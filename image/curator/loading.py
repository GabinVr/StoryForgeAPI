import os
from typing import Optional, Sequence

from PIL import Image

from curator.entities import ImageCandidate
from curator.helpers import load_rgb_image


def load_image_candidates(
    image_list: Optional[Sequence[Image.Image]] = None,
    directory_path: Optional[str] = None,
):
    if directory_path is not None:
        filenames = sorted(
            os.path.join(directory_path, name)
            for name in os.listdir(directory_path)
            if name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff"))
        )
        candidates = []
        for path in filenames:
            with Image.open(path) as image:
                candidates.append(ImageCandidate(path=path, image=load_rgb_image(image, path)))
        return candidates

    if image_list is None:
        raise ValueError("Either image_list or directory_path must be provided.")

    candidates = []
    for index, image in enumerate(image_list):
        path = getattr(image, "filename", None) or f"in_memory_{index}.png"
        candidates.append(ImageCandidate(path=path, image=load_rgb_image(image, path)))
    return candidates
