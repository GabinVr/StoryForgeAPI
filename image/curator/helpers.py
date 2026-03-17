import os

import cv2
import numpy as np
from PIL import Image


def pretty_filename(filename):
    if isinstance(filename, (list, tuple)):
        return [os.path.basename(item) for item in filename]
    return os.path.basename(filename)


def load_rgb_image(image: Image.Image, path: str):
    image.load()
    loaded = image.convert("RGB")
    loaded.filename = path
    return loaded


def pil_to_cv2(image: Image.Image):
    image = image.convert("RGB")
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
