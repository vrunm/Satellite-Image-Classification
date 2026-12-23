import json
import math
import pathlib

import folium
import onnxruntime as ort
import pandas as pd
import requests
import streamlit as st
from PIL import Image, UnidentifiedImageError
from rasterio.errors import RasterioError
from streamlit_folium import st_folium

import geocode
import places
import satellite
from landcover import CLASSES, LABELS, to_array
from globe_page import globe_page
from ocean_page import ocean_page
from wildfire_page import wildfire_page

ROOT = pathlib.Path(__file__).parent
EUROPE_ONLY = (
    "The model learned from European imagery and knows only these 10 classes. "
    "Deserts, snow, clouds and unfamiliar landscapes will be given a wrong label."
)


@st.cache_resource
def load_session():
    return ort.InferenceSession(str(ROOT / "model" / "landcover.onnx"),
                                providers=["CPUExecutionProvider"])


def load_json(name):
    return json.loads((ROOT / "model" / name).read_text())


def predict(array):
    probs = load_session().run(None, {"image": array[None]})[0][0]
    return dict(zip(CLASSES, probs.tolist()))


def show_result(img, probs):
    best = max(probs, key=probs.get)
    picture, result = st.columns(2)
    picture.image(img, width=320)
    with result:
        st.subheader(f"{LABELS[best]} ({probs[best]:.1%})")
        st.bar_chart({LABELS[name]: p for name, p in probs.items()})


@st.cache_data(ttl=24 * 3600, show_spinner="Searching...")
def search_places(query):
    return geocode.search(query)


@st.cache_data(ttl=24 * 3600, max_entries=500, show_spinner="Fetching the satellite image...")
def fetch_chip(lat, lon):
    return satellite.fetch_chip(lat, lon)


@st.cache_resource(show_spinner="Loading major places (first time only)...")
def load_places():
    return places.load()


def zoom_for(box):
    south, west, north, east = box
    span = max(east - west, (north - south) * 2, 0.01)
    return max(2, min(13, int(math.log2(360 / span)) + 1))


def view_of(box, point=None):
    south, west, north, east = box
    return (point or ((south + north) / 2, (west + east) / 2)), zoom_for(box)


def search_picker():
    """Returns (center, zoom, geometries) for a searched place, or None."""
    with st.form("search"):
        query = st.text_input("Place", placeholder="Lake Geneva")
        if st.form_submit_button("Search") and query.strip():
            try:
                st.session_state.places = search_places(query.strip())
                if not st.session_state.places:
                    st.warning("No place found.")
            except requests.RequestException:
                st.session_state.places = []
                st.error("Search is unavailable right now. You can still click the map.")
    found = st.session_state.get("places")
    if not found:
        return None
    place = st.selectbox("Matches", found, format_func=lambda p: p["name"])
    st.caption("Search results © OpenStreetMap contributors")
    center, zoom = view_of(place["bounds"], (place["lat"], place["lon"]))
    return center, zoom, [place["geometry"]] if place["geometry"] else []


def browse_picker():
    """Returns (center, zoom, geometries) for a place from the list, or None."""
    try:
        major = load_places()
    except requests.RequestException:
        st.error("The list of places could not be loaded. Try search instead.")
        return None
    first, second = st.columns(2)
    kind = first.selectbox("Type of place", list(major))
    name = second.selectbox(f"Place ({len(major[kind])})", list(major[kind]), index=None,
                            placeholder="Choose or type a name")
    st.caption("Places and outlines from Natural Earth")
    if not name:
        return None
    geometries = major[kind][name]
    box = places.bounds(geometries)
    center, zoom = view_of(box)
    if box[0] == box[2] and box[1] == box[3]:  # a single point
        zoom = 10
    return center, zoom, geometries


def map_page():
    st.write("Find a place, then click the map to classify the 640 m square around that point.")
    how = st.radio("Find a place by", ["Search", "Browse major places"], horizontal=True)
    chosen = search_picker() if how == "Search" else browse_picker()
    center, zoom, shapes = chosen or ((48.8566, 2.3522), 5, [])

    if st.session_state.get("view") != (center, zoom):  # moved to another place
        st.session_state.view = (center, zoom)
        st.session_state.pop("point", None)
    point = st.session_state.get("point")
    marker = folium.FeatureGroup()
    for geometry in shapes:
        if geometry["type"] != "Point":
            folium.GeoJson(geometry, interactive=False, style_function=lambda _: {
                "color": "#B45309", "weight": 3, "fillOpacity": 0.1}).add_to(marker)
        else:
            lon, lat = geometry["coordinates"][:2]
            folium.CircleMarker((lat, lon), radius=8, color="#B45309",
                                interactive=False).add_to(marker)
    if point:
        lat, lon = point
        dlat = 320 / 111_320
        dlon = dlat / max(0.01, abs(math.cos(math.radians(lat))))
        folium.Rectangle([(lat - dlat, lon - dlon), (lat + dlat, lon + dlon)],
                         color="#0B5CAD", fill=False).add_to(marker)
    clicked = st_folium(folium.Map(location=center, zoom_start=zoom), center=center, zoom=zoom,
                        feature_group_to_add=marker, height=450, use_container_width=True,
                        returned_objects=["last_clicked"], key="map")
    last = (clicked or {}).get("last_clicked")
    # The map keeps reporting its last click, so act only on a new one.
    if last and last != st.session_state.get("last_click"):
        st.session_state.last_click = last
        new = (round(last["lat"], 5), round(satellite.normalise_longitude(last["lng"]), 5))
        if new != point:
            st.session_state.point = new
            st.rerun()

    st.caption(EUROPE_ONLY)
    if not point:
        return
    try:
        chip, day = fetch_chip(*point)
    except satellite.NoImagery as err:
        st.warning(str(err))
        return
    except (requests.RequestException, RasterioError):
        st.error("The satellite imagery service could not be reached. Try again shortly.")
        return
    show_result(Image.fromarray(chip).resize((320, 320), Image.NEAREST), predict(chip))
    st.caption(f"Summer image from {day}. {satellite.ATTRIBUTION}. Scores are not calibrated probabilities.")


def upload_page():
    st.write("Classify a satellite image tile. It works best on tiles about 640 m across.")
    upload = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    examples = [name for name in CLASSES if (ROOT / "examples" / f"{name}.jpg").exists()]
    example = st.selectbox("Or try an example", [None, *examples],
                           format_func=lambda c: LABELS[c] if c else "Choose")
    source = upload or (ROOT / "examples" / f"{example}.jpg" if example else None)
    if source:
        try:
            img = Image.open(source)
            img.load()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            st.error("That file could not be read as an image.")
        else:
            show_result(img, predict(to_array(img)))
    st.caption(EUROPE_ONLY)


def results_page():
    metrics = load_json("landcover_metrics.json")
    check = load_json("map_check.json")
    first, second = st.columns(2)
    first.metric("Accuracy on EuroSAT test tiles", f"{metrics['accuracy']:.1%}")
    second.metric("Hand-picked map spots correct", f"{check['agree']} of {check['places']}")
    st.write(f"{metrics['images']['test']} test tiles from a part of Europe not used in training.")

    names = [LABELS[name] for name in CLASSES]
    st.subheader("By class")
    st.dataframe(pd.DataFrame(
        {title: [f"{metrics['by_class'][name][key]:.1%}" for name in CLASSES]
         for title, key in (("Precision", "precision"), ("Recall", "recall"))},
        index=names), width="stretch")
    st.subheader("Confusion matrix")
    st.caption("Rows are the true class, columns are the predicted class.")
    st.dataframe(pd.DataFrame(metrics["confusion_matrix"], index=names, columns=names),
                 width="stretch")
    st.subheader("Check on live imagery")
    st.caption("A small sanity check on live Sentinel-2 images, not an accuracy estimate.")
    st.dataframe(pd.DataFrame(check["results"]), width="stretch", hide_index=True)


AREAS = {"Map": map_page, "Upload an image": upload_page, "Model results": results_page,
         "Ocean currents": ocean_page, "Wildfire risk": wildfire_page,
         "Live Earth": globe_page}

st.set_page_config(page_title="Satellite Image Classifier", page_icon="🛰️", layout="wide")
st.title("Satellite Image Classifier")
st.sidebar.title("Menu")
AREAS[st.sidebar.radio("Area", list(AREAS))]()
