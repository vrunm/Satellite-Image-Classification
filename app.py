import json
import pathlib

import onnxruntime as ort
import streamlit as st
from PIL import Image, UnidentifiedImageError

from preprocess import CLASSES, predict

ROOT = pathlib.Path(__file__).parent


@st.cache_resource
def load_session():
    return ort.InferenceSession(
        str(ROOT / "model" / "classifier.onnx"), providers=["CPUExecutionProvider"]
    )


st.set_page_config(page_title="Satellite Image Classifier", page_icon="🛰️")
st.title("Satellite Image Classifier")
st.write(
    "Classifies a satellite image tile as cloudy, desert, green area or water. "
    "It only knows these four classes, so any other picture still gets one of them."
)

upload = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
example = st.selectbox("Or try an example", [None, *CLASSES], format_func=lambda c: c or "Choose")
source = upload or (ROOT / "examples" / f"{example}.png" if example else None)

if source:
    try:
        img = Image.open(source)
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        st.error("That file could not be read as an image.")
    else:
        probs = predict(load_session(), img)
        best = max(probs, key=probs.get)
        st.image(img, width=320)
        st.subheader(f"{best.replace('_', ' ')} ({probs[best]:.1%})")
        st.bar_chart(probs)

metrics = json.loads((ROOT / "model" / "metrics.json").read_text())
st.caption(
    f"Model: {metrics['model']} with a linear head. "
    f"Accuracy on {metrics['split']['test']} held-out images: {metrics['test_accuracy']:.1%}."
)
if "dinov3" in metrics["model"]:
    st.caption("Built with DINOv3.")
