"""The "Wildfire risk" page."""
import datetime as dt
import json
import pathlib

import folium
import numpy as np
import onnxruntime as ort
import pandas as pd
import requests
import streamlit as st

import wildfire as wf
from ocean_page import legend, overlay, show_map

ROOT = pathlib.Path(__file__).parent
STOPS = ["#fff7bc", "#fec44f", "#ec7014", "#cc4c02", "#662506"]
TOP = 0.6  # probability at the top of the colour scale


@st.cache_resource
def load_model():
    return ort.InferenceSession(str(ROOT / "model" / "wildfire.onnx"),
                                providers=["CPUExecutionProvider"])


@st.cache_data
def load_test_weeks():
    with np.load(ROOT / "wildfire_data" / "test_weeks.npz") as data:
        return {name: data[name] for name in data.files}


@st.cache_data(ttl=6 * 3600, show_spinner="Fetching 30 days of weather...")
def latest_prediction():
    """(probability grid with NaN outside the US, date of the newest weather)."""
    weather, date = wf.fetch_recent()
    with np.load(ROOT / "model" / "wildfire_usual_rate.npz") as data:
        x = wf.features(weather, date, data["rate"].astype(np.float32))
    ok = wf.land(weather).ravel()
    grid = np.full(ok.shape, np.nan)
    session = load_model()
    grid[ok] = session.run(None, {session.get_inputs()[0].name: x[ok]})[1][:, 1]
    return grid.reshape(wf.ROWS, wf.COLS), date


def week_text(date):
    """The seven days predicted from weather up to `date`."""
    first, last = date + dt.timedelta(days=1), date + dt.timedelta(days=wf.AHEAD)
    return f"{first:%-d %B %Y} to {last:%-d %B %Y}"


def risk_map(probability, observed=None):
    layer = folium.FeatureGroup()
    # Fade out near zero so the base map stays readable.
    shown = np.where(probability >= 0.02, probability, np.nan)
    overlay(shown[::-1], wf.BOUNDS, 0, TOP, STOPS).add_to(layer)
    if observed is not None:
        cells = np.where(observed, 1.0, np.nan)
        overlay(cells[::-1], wf.BOUNDS, 0, 1, ["#1d4ed8", "#1d4ed8"]).add_to(layer)
    show_map(layer, (38.5, -96.0), 4, "fire_map")
    legend(0, TOP, STOPS, "or higher: modelled chance of a detected fire")


def latest_view():
    try:
        probability, date = latest_prediction()
    except (requests.RequestException, ValueError, IndexError):
        st.error("The weather service could not be reached. Try again shortly, "
                 "or look at past weeks.")
        return
    st.write(f"**{week_text(date)}**, predicted from weather up to {date:%-d %B}.")
    risk_map(probability)


def past_view():
    data = load_test_weeks()
    dates = [dt.date.fromisoformat(d) for d in data["dates"]]
    peak = int(data["observed"].sum(axis=(1, 2)).argmax())
    date = st.selectbox("Week", dates, index=peak, format_func=week_text)
    k = dates.index(date)
    probability = np.where(data["predicted"][k] == 255, np.nan, data["predicted"][k] / 200)
    seen = data["observed"][k] & ~np.isnan(probability)
    show = st.toggle("Show where satellites then detected fire (blue)")
    risk_map(probability, seen if show else None)
    top = np.nan_to_num(probability) >= 0.3
    first, second = st.columns(2)
    first.metric("Cells with a detected fire", f"{int(seen.sum()):,}")
    second.metric("Fire cells among those rated 30% or more",
                  f"{seen[top].mean():.0%}" if top.any() else "none rated that high")
    st.caption("These weeks are from 2023 to 2025, which the model did not train on.")


def accuracy():
    metrics = json.loads((ROOT / "model" / "wildfire_metrics.json").read_text())
    st.subheader("How good is it?")
    st.write(f"Tested on {metrics['test_years'][0]} to {metrics['test_years'][1]}. "
             f"{metrics['share_of_test_cell_weeks_with_fire']:.1%} of cell-weeks had a fire. "
             "Higher is better except for the Brier score.")
    rows = {"This model": metrics["model"],
            "Usual rate for the cell and month": metrics["usual_rate_baseline"],
            "Fire-weather index (ERC) alone": metrics["erc_baseline"]}
    st.write("**The model is only slightly better than the usual rate.** Most of what it shows is "
             "where and when fires normally happen; this week's weather adds a little.")
    st.dataframe(pd.DataFrame(
        [{"Method": name, "Average precision": s["average_precision"], "ROC AUC": s["roc_auc"],
          "Brier score": s.get("brier")} for name, s in rows.items()]),
        hide_index=True, width="stretch")


VIEWS = {"Past weeks": past_view, "Latest forecast": latest_view}


def wildfire_page():
    st.write("A machine learning estimate of where satellites are likely to detect vegetation "
             "fire in a 7-day period, on cells about 25 km across. Contiguous US only.")
    st.warning("Not for safety or evacuation decisions. It does not predict where a particular "
               "fire starts, how big it gets or where it spreads, and it counts planned and "
               "farm burns. For warnings see [weather.gov/fire](https://www.weather.gov/fire/).")
    VIEWS[st.radio("Show", list(VIEWS), horizontal=True, key="fire_view")]()
    accuracy()
    st.caption("Fire detections: NASA FIRMS, VIIRS on Suomi NPP. Weather: "
               "[gridMET](https://www.climatologylab.org/gridmet.html).")
