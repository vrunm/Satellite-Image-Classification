"""Zero-shot inference shared by the evaluation script, the tests and the app."""
import numpy as np
from PIL import Image

CLASSES = ["cloudy", "desert", "green_area", "water"]


def preprocess(img: Image.Image, config: dict) -> np.ndarray:
    """Resize and normalise the way the pretrained image encoder expects."""
    img = img.convert("RGB").resize((224, 224), config["resample"])
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - np.float32(config["mean"])) / np.float32(config["std"])
    return x.transpose(2, 0, 1)


def embed_image(session, img: Image.Image, config: dict) -> np.ndarray:
    names = [o.name for o in session.get_outputs()]
    output = "image_embeds" if "image_embeds" in names else "pooler_output"
    emb = session.run([output], {"pixel_values": preprocess(img, config)[None]})[0][0]
    return emb / np.linalg.norm(emb)


def scores(image_emb: np.ndarray, text_embs: np.ndarray) -> np.ndarray:
    """Relative score per class: softmax of scaled cosine similarity."""
    logits = 100.0 * text_embs @ image_emb
    e = np.exp(logits - logits.max())
    return e / e.sum()


def predict(session, img: Image.Image, config: dict) -> dict:
    s = scores(embed_image(session, img, config), np.float32(config["text_embeddings"]))
    return dict(zip(CLASSES, s.tolist()))
