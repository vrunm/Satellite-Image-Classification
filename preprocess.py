"""Preprocessing and inference shared by training, the tests and the app."""
import numpy as np
from PIL import Image

CLASSES = ["cloudy", "desert", "green_area", "water"]


def preprocess(img: Image.Image) -> np.ndarray:
    """Return a (3, 224, 224) float32 array in [0, 1].

    In the dataset, water and green_area images are smaller than cloudy and
    desert ones. Shrinking everything to 64x64 first stops the model from using
    sharpness as a clue to the class.
    """
    img = img.convert("RGB").resize((64, 64), Image.BICUBIC)
    img = img.resize((224, 224), Image.BICUBIC)
    return np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0


def predict(session, img: Image.Image) -> dict:
    probs = session.run(None, {"image": preprocess(img)[None]})[0][0]
    return dict(zip(CLASSES, probs.tolist()))
