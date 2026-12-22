import json
import pathlib

import onnxruntime as ort
import streamlit as st
from huggingface_hub import hf_hub_download
from PIL import Image, UnidentifiedImageError

from preprocess import CLASSES, predict

ROOT = pathlib.Path(__file__).parent


CONFIG = json.loads((ROOT / "model" / "config.json").read_text())


@st.cache_resource(show_spinner="Downloading the model (first visit only)...")
def load_session():
    path = hf_hub_download(CONFIG["repo"], CONFIG["file"], revision=CONFIG["revision"])
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


st.set_page_config(page_title="Satellite Image Classifier", page_icon="🛰️")
st.title("Satellite Image Classifier")
st.write(
    "Classifies a satellite image tile as cloudy, desert, green area or water. "
    "It only knows these four classes, so any other picture still gets one of them."
)

upload = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
example = st.selectbox("Or try an example", [None, *CLASSES], format_func=lambda c: c or "Choose")
source = upload or (ROOT / "examples" / f"{example}.jpg" if example else None)

if source:
    try:
        img = Image.open(source)
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        st.error("That file could not be read as an image.")
    else:
        probs = predict(load_session(), img, CONFIG)
        best = max(probs, key=probs.get)
        st.image(img, width=320)
        st.subheader(f"{best.replace('_', ' ')} ({probs[best]:.1%})")
        st.bar_chart(probs)

metrics = json.loads((ROOT / "model" / "metrics.json").read_text())
st.caption(
    f"Zero-shot model: {metrics['model']}, with no training on this dataset. "
    f"Accuracy on {metrics['test_images']} test images: {metrics['test_accuracy']:.1%}. "
    "The percentages above are relative scores, not calibrated probabilities."
)
