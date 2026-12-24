"""The "Wildfire risk" page."""
import datetime as dt
import json

import folium
import numpy as np
import onnxruntime as ort
import pandas as pd
import requests
import streamlit as st

from satapp.ocean.page import legend, overlay, show_map
from satapp.paths import ROOT
from satapp.regions import FIRE_BOXES as BOXES
from satapp.wildfire import us as wf
from satapp.wildfire import worldwide as gf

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


def risk_map(probability, bounds, center, zoom, top, observed=None, key="fire_map"):
    """Both grids must be south row first."""
    layer = folium.FeatureGroup()
    # Fade out near zero so the base map stays readable.
    shown = np.where(probability >= 0.02, probability, np.nan)
    overlay(shown, bounds, 0, top, STOPS).add_to(layer)
    if observed is not None:
        cells = np.where(observed, 1.0, np.nan)
        overlay(cells, bounds, 0, 1, ["#1d4ed8", "#1d4ed8"]).add_to(layer)
    show_map(layer, center, zoom, key)
    legend(0, top, STOPS, "or higher: modelled chance of a detected fire")


def us_map(probability, observed=None):
    # The US grid is stored north row first.
    risk_map(probability[::-1], wf.BOUNDS, (38.5, -96.0), 4, TOP,
             None if observed is None else observed[::-1])


def latest_view():
    try:
        probability, date = latest_prediction()
    except (requests.RequestException, ValueError, IndexError):
        st.error("The weather service could not be reached. Try again shortly, "
                 "or look at past weeks.")
        return
    st.write(f"**{week_text(date)}**, predicted from weather up to {date:%-d %B}.")
    us_map(probability)


def past_weeks(data, show_map_of):
    """Week picker and map for stored test predictions."""
    dates = [dt.date.fromisoformat(d) for d in data["dates"]]
    peak = int(data["observed"].sum(axis=(1, 2)).argmax())
    date = st.selectbox("Week", dates, index=peak, format_func=week_text)
    k = dates.index(date)
    probability = np.where(data["predicted"][k] == 255, np.nan, data["predicted"][k] / 200)
    seen = data["observed"][k] & ~np.isnan(probability)
    show = st.toggle("Show where satellites then detected fire (blue)")
    show_map_of(probability, seen if show else None)
    top = np.nan_to_num(probability) >= 0.3
    first, second = st.columns(2)
    first.metric("Cells with a detected fire", f"{int(seen.sum()):,}")
    second.metric("Fire cells among those rated 30% or more",
                  f"{seen[top].mean():.0%}" if top.any() else "none rated that high")
    st.caption(f"These weeks are from {dates[0].year} to {dates[-1].year}, "
               "which the model did not train on.")


def past_view():
    past_weeks(load_test_weeks(), us_map)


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


def slug(region):
    return region.lower().replace(" ", "_")


def global_regions():
    """Regions whose model passed and was saved."""
    return [r for r in BOXES if (ROOT / "model" / f"fire_{slug(r)}.onnx").exists()]


@st.cache_resource
def load_region(region):
    session = ort.InferenceSession(str(ROOT / "model" / f"fire_{slug(region)}.onnx"),
                                   providers=["CPUExecutionProvider"])
    with np.load(ROOT / "model" / f"fire_{slug(region)}_usual.npz") as data:
        return session, data["mask"], data["usual"].astype(np.float32)


@st.cache_data(max_entries=2)
def load_region_weeks(region):
    with np.load(ROOT / "wildfire_data" / f"{slug(region)}.npz") as data:
        return {name: data[name] for name in data.files}


@st.cache_resource(ttl=6 * 3600, show_spinner="Fetching 30 days of weather...")
def recent_weather():
    """Worldwide, so one download serves every region."""
    return gf.fetch_recent()


def predict_region(region, weather, date):
    session, mask, usual = load_region(region)
    lats, lons = gf.grid(region)
    row, col = np.nonzero(mask)
    wrow, wcol = gf.weather_index(lats[row], lons[col])
    x = gf.features({n: v[:, wrow, wcol] for n, v in weather.items()}, date,
                    lats[row].astype(np.float32), lons[col].astype(np.float32),
                    usual[gf.mid_month(date), row, col])
    ok = np.isfinite(x).all(axis=1)
    grid = np.full(mask.shape, np.nan)
    grid[row[ok], col[ok]] = session.run(None, {session.get_inputs()[0].name: x[ok]})[1][:, 1]
    return grid


def region_page(region):
    metrics = json.loads((ROOT / "model" / "fire_global_metrics.json").read_text())[region]
    crop = (" In India many detections are farmers burning crop residue."
            if region == "India" else "")
    official = ("[EFFIS](https://forest-fire.emergency.copernicus.eu/)" if region == "Europe"
                else "[GWIS](https://gwis.jrc.ec.europa.eu/)")
    st.write(f"A machine learning estimate of where satellites are likely to detect vegetation "
             f"fire in {region} in a 7-day period, on cells about 25 km across.")
    st.warning("Not for safety or evacuation decisions. It does not predict where a particular "
               "fire starts, how big it gets or where it spreads, and it counts planned and "
               f"farm burns.{crop} Follow local authorities; see also {official}.")
    south, north, west, east = BOXES[region]

    def draw(probability, observed=None):
        risk_map(probability, gf.bounds(region), ((south + north) / 2, (west + east) / 2),
                 4 if region == "India" else 3, metrics["colour_top"], observed,
                 key=f"fire_{slug(region)}")

    if st.radio("Show", ["Past weeks", "Latest forecast"], horizontal=True,
                key="fire_view") == "Past weeks":
        past_weeks(load_region_weeks(region), draw)
    else:
        try:
            weather, date = recent_weather()
        except (requests.RequestException, ValueError):
            st.error("The weather service could not be reached. Try again shortly, "
                     "or look at past weeks.")
        else:
            st.write(f"**{week_text(date)}**, predicted from weather up to {date:%-d %B}.")
            draw(predict_region(region, weather, date))
    st.subheader("How good is it?")
    st.write(f"Tested on 2024 and 2025. {metrics['share_of_test_cell_weeks_with_fire']:.1%} of "
             "cell-weeks had a fire. Higher is better except for the Brier score. "
             "**Compare the model with the usual rate: the gap is what the weather adds.**")
    st.dataframe(pd.DataFrame(
        [{"Method": name, "Average precision": s["average_precision"], "ROC AUC": s["roc_auc"],
          "Brier score": s["brier"]} for name, s in
         (("This model", metrics["model"]),
          ("Usual rate for the cell and month", metrics["usual_rate"]))]),
        hide_index=True, width="stretch")
    st.caption("Fire detections: NASA FIRMS, VIIRS on Suomi NPP. Weather: "
               "[NASA POWER](https://power.larc.nasa.gov/). Region outlines: Natural Earth.")


def wildfire_page():
    region = st.radio("Region", ["United States", *global_regions()], horizontal=True,
                      key="fire_region")
    if region == "United States":
        us_page()
    else:
        region_page(region)


def us_page():
    st.write("A machine learning estimate of where satellites are likely to detect vegetation "
             "fire in a 7-day period, on cells about 25 km across. Contiguous US only.")
    st.warning("Not for safety or evacuation decisions. It does not predict where a particular "
               "fire starts, how big it gets or where it spreads, and it counts planned and "
               "farm burns. For warnings see [weather.gov/fire](https://www.weather.gov/fire/).")
    VIEWS[st.radio("Show", list(VIEWS), horizontal=True, key="fire_view")]()
    accuracy()
    st.caption("Fire detections: NASA FIRMS, VIIRS on Suomi NPP. Weather: "
               "[gridMET](https://www.climatologylab.org/gridmet.html).")
