import json
import pathlib

import onnxruntime as ort
import streamlit as st
from PIL import Image, UnidentifiedImageError

from landcover import CLASSES, to_array

ROOT = pathlib.Path(__file__).parent


@st.cache_resource
def load_session():
    return ort.InferenceSession(str(ROOT / "model" / "landcover.onnx"),
                                providers=["CPUExecutionProvider"])


def predict(img):
    probs = load_session().run(None, {"image": to_array(img)[None]})[0][0]
    return dict(zip(CLASSES, probs.tolist()))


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
        probs = predict(img)
        best = max(probs, key=probs.get)
        st.image(img, width=320)
        st.subheader(f"{best.replace('_', ' ')} ({probs[best]:.1%})")
        st.bar_chart(probs)

metrics = json.loads((ROOT / "model" / "landcover_metrics.json").read_text())
st.caption(
    "MobileNetV2 with a final layer trained on this dataset. "
    f"Accuracy on {metrics['images']['test']} held-out images: {metrics['trained']['accuracy']:.1%}. "
    "Each class seems to come from a single source, so expect lower accuracy on other imagery. "
    "The percentages above are not calibrated probabilities."
)
