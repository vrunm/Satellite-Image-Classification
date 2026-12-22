"""Image preprocessing shared by training and serving."""
import numpy as np
from PIL import Image

CLASSES = ["cloudy", "desert", "green_area", "water"]
SIZE = 64  # smallest size in the dataset, so image size cannot give the class away


def to_array(img: Image.Image) -> np.ndarray:
    """Any PIL image (RGB, CMYK, RGBA, grey) -> uint8 array of shape (64, 64, 3).

    This is the model's input. Upscaling and normalisation happen inside the model.
    """
    return np.array(img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR), dtype=np.uint8)
