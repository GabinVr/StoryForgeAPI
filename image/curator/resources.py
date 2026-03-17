import os
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import torch
from facenet_pytorch import MTCNN
from torchvision import transforms
from transformers import AutoModelForImageSegmentation, CLIPModel, CLIPProcessor

from curator.AestheticPredicteur import AestheticPredictor
from curator.config import CLIP_MODEL_NAME, MODEL_DIR, SALIENCY_MODEL_NAME


@dataclass
class CuratorResources:
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    dtype: torch.dtype = field(init=False)
    clip_model: Optional[CLIPModel] = None
    clip_processor: Optional[CLIPProcessor] = None
    aesthetic_predictor: Optional[AestheticPredictor] = None
    brisque_algorithm: Optional[Any] = None
    saliency_transform: Optional[transforms.Compose] = None
    saliency_model: Optional[AutoModelForImageSegmentation] = None
    face_detector: Optional[MTCNN] = None

    def __post_init__(self):
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32

    def get_clip_bundle(self):
        if self.clip_model is None or self.clip_processor is None or self.aesthetic_predictor is None:
            weights_path = f"{MODEL_DIR}/sac+logos+ava1-l14-linearMSE.pth"
            if not os.path.exists(weights_path):
                raise FileNotFoundError(f"Aesthetic weights not found: {weights_path}")

            print(f"Using device: {self.device}")
            print(f"Loading CLIP model: {CLIP_MODEL_NAME}...")
            self.clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(self.device)
            self.clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)

            print(f"Loading aesthetic predictor weights from: {weights_path}...")
            state_dict = torch.load(weights_path, map_location=self.device, weights_only=True)
            first_layer = state_dict["layers.0.weight"]
            predictor = AestheticPredictor(first_layer.shape[1])
            predictor.load_state_dict(state_dict)
            predictor.to(self.device)
            predictor.eval()
            self.aesthetic_predictor = predictor
            print("CLIP and aesthetic predictor loaded.")

        return self.clip_model, self.clip_processor, self.aesthetic_predictor

    def get_brisque_algorithm(self):
        if self.brisque_algorithm is None:
            if not hasattr(cv2, "quality") or not hasattr(cv2.quality, "QualityBRISQUE_create"):
                raise RuntimeError(
                    "OpenCV BRISQUE is unavailable. Install a build with the quality module, "
                    "typically `opencv-contrib-python`."
                )
            model_path = f"{MODEL_DIR}/brisque_model_live.yml"
            range_path = f"{MODEL_DIR}/brisque_range_live.yml"
            if not os.path.exists(model_path) or not os.path.exists(range_path):
                raise FileNotFoundError(
                    f"BRISQUE model files not found at {model_path} and {range_path}"
                )
            self.brisque_algorithm = cv2.quality.QualityBRISQUE_create(model_path, range_path)
        return self.brisque_algorithm

    def get_saliency_bundle(self):
        if self.saliency_model is None or self.saliency_transform is None:
            print(f"Loading saliency model: {SALIENCY_MODEL_NAME}...")
            self.saliency_model = AutoModelForImageSegmentation.from_pretrained(
                SALIENCY_MODEL_NAME,
                trust_remote_code=True,
                torch_dtype=self.dtype,
                weights_only=True,
            ).to(self.device)
            self.saliency_model.eval()
            self.saliency_transform = transforms.Compose(
                [
                    transforms.Resize((1024, 1024)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )
        return self.saliency_transform, self.saliency_model

    def get_face_detector(self):
        if self.face_detector is None:
            self.face_detector = MTCNN(keep_all=True, device=self.device)
        return self.face_detector
