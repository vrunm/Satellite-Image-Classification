"""Classes and image preprocessing shared by training and serving."""
import numpy as np
from PIL import Image

# EuroSAT folder names, in model output order.
LABELS = {
    "AnnualCrop": "annual crop",
    "Forest": "forest",
    "HerbaceousVegetation": "herbaceous vegetation",
    "Highway": "highway",
    "Industrial": "industrial",
    "Pasture": "pasture",
    "PermanentCrop": "permanent crop",
    "Residential": "residential",
    "River": "river",
    "SeaLake": "sea or lake",
}
CLASSES = list(LABELS)
SIZE = 64  # EuroSAT tiles are 64x64 pixels at 10 m, so 640 m on each side


def to_array(img: Image.Image) -> np.ndarray:
    """Any PIL image -> uint8 RGB array of shape (64, 64, 3), the model's input."""
    return np.array(img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR), dtype=np.uint8)
