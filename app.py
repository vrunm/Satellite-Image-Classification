import json
import pathlib

import onnxruntime as ort
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from landcover import CLASSES, to_array

ROOT = pathlib.Path(__file__).parent


def label(name):
    return name.replace("_", " ")


@st.cache_resource
def load_session():
    return ort.InferenceSession(str(ROOT / "model" / "landcover.onnx"),
                                providers=["CPUExecutionProvider"])


def load_metrics():
    return json.loads((ROOT / "model" / "landcover_metrics.json").read_text())


def predict(img):
    probs = load_session().run(None, {"image": to_array(img)[None]})[0][0]
    return dict(zip(CLASSES, probs.tolist()))


def classify_page():
    st.write(
        "Classifies a satellite image tile as cloudy, desert, green area or water. "
        "It only knows these four classes, so any other picture still gets one of them."
    )
    upload = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    example = st.selectbox("Or try an example", [None, *CLASSES],
                           format_func=lambda c: label(c) if c else "Choose")
    source = upload or (ROOT / "examples" / f"{example}.jpg" if example else None)
    if not source:
        return
    try:
        img = Image.open(source)
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        st.error("That file could not be read as an image.")
        return

    probs = predict(img)
    best = max(probs, key=probs.get)
    picture, result = st.columns(2)
    picture.image(img, width=320)
    with result:
        st.subheader(f"{label(best)} ({probs[best]:.1%})")
        st.bar_chart({label(name): p for name, p in probs.items()})
    st.caption("The percentages are not calibrated probabilities.")


def results_page():
    metrics = load_metrics()
    trained, clip = metrics["trained"], metrics["zero_shot_clip"]
    st.write(f"Measured on {metrics['images']['test']} images kept out of training.")
    first, second = st.columns(2)
    first.metric("Accuracy, trained model", f"{trained['accuracy']:.1%}")
    second.metric("Accuracy, CLIP with no training", f"{clip['accuracy']:.1%}")

    st.subheader("Recall by class")
    st.dataframe(pd.DataFrame(
        {title: [f"{scores['by_class'][name]['recall']:.1%}" for name in CLASSES]
         for title, scores in (("Trained model", trained), ("CLIP", clip))},
        index=[label(name) for name in CLASSES],
    ), width="stretch")

    st.subheader("Confusion matrix, trained model")
    st.caption("Rows are the true class, columns are the predicted class.")
    names = [label(name) for name in CLASSES]
    st.dataframe(pd.DataFrame(trained["confusion_matrix"], index=names, columns=names),
                 width="stretch")
    st.info("Each class seems to come from a single source, so expect lower accuracy on other imagery.")


AREAS = {"Classify an image": classify_page, "Model results": results_page}

st.set_page_config(page_title="Satellite Image Classifier", page_icon="🛰️", layout="wide")
st.title("Satellite Image Classifier")
st.sidebar.title("Menu")
AREAS[st.sidebar.radio("Area", list(AREAS))]()
