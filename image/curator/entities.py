from dataclasses import dataclass, field
from typing import Optional

import imagehash
import torch
from PIL import Image


@dataclass
class FaceBox:
    x: int
    y: int
    w: int
    h: int
    area: int

    def as_dict(self):
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h, "area": self.area}


@dataclass
class ImageCandidate:
    path: str
    image: Image.Image
    phash: Optional[imagehash.ImageHash] = None
    clip_features: Optional[torch.Tensor] = None
    brisque_score: Optional[float] = None
    aesthetic_score: Optional[float] = None
    combined_score: Optional[float] = None
    saliency_map: Optional[Image.Image] = None
    faces: list[FaceBox] = field(default_factory=list)
    faces_loaded: bool = False
    faces_map: Optional[Image.Image] = None
    protected_boxes: list[FaceBox] = field(default_factory=list)
    protected_boxes_loaded: bool = False
    protected_map: Optional[Image.Image] = None
    saliency_box: Optional[FaceBox] = None
    saliency_box_loaded: bool = False
    background_interest_map: Optional[Image.Image] = None
    background_focus_box: Optional[FaceBox] = None
    background_focus_box_loaded: bool = False
    background_interest_score: float = 0.0
    attention_map: Optional[Image.Image] = None
    crop_box: Optional[tuple[int, int, int, int]] = None
    cropped_image: Optional[Image.Image] = None

    def __post_init__(self):
        self.image = self.image.convert("RGB")
        self.image.filename = self.path

    @property
    def filename(self):
        return self.path

    def clone_image(self):
        cloned = self.image.copy()
        cloned.filename = self.path
        return cloned
