"""The "Ocean currents" page."""
import folium
import numpy as np
import pandas as pd
import requests
import streamlit as st
from streamlit_folium import st_folium

from satapp.ocean import currents
from satapp.paths import ROOT
from satapp.regions import BOXES

GOFLOW_FILE = ROOT / "ocean_data" / "goflow_gulfstream.npz"
SPEED_STOPS = ["#0d2c6b", "#1f78b4", "#35b779", "#fde725", "#e6550d"]
ANOMALY_STOPS = ["#08306b", "#4292c6", "#f7f7f7", "#ef6548", "#7f0000"]
MAX_SPEED = 1.5  # m/s, top of the colour scale
MAX_ANOMALY = 4.0  # degrees C, either side of zero
SAVED_NOTE = "The data server could not be reached, so this is a saved copy."


def colourise(values, low, high, stops):
    """RGBA image of a 2D array. NaN cells are transparent."""
    rgb = np.array([[int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)] for c in stops])
    scaled = np.clip((np.nan_to_num(values) - low) / (high - low), 0, 1)
    at = np.linspace(0, 1, len(stops))
    channels = [np.interp(scaled, at, rgb[:, i]) for i in range(3)]
    rgba = np.dstack([*channels, np.where(np.isnan(values), 0.0, 0.85)])
    # Bytes, because folium rescales each channel of a float image to its maximum.
    return np.rint(rgba * 255).astype(np.uint8)


def overlay(values, bounds, low, high, stops):
    """Map layer for a grid whose first row is the southernmost."""
    return folium.raster_layers.ImageOverlay(
        colourise(values, low, high, stops)[::-1], bounds=bounds, mercator_project=True)


def legend(low, high, stops, unit):
    st.html(f'<div style="display:flex;gap:8px;align-items:center">{low:g}'
            f'<div style="width:240px;height:12px;background:linear-gradient(90deg,'
            f'{",".join(stops)})"></div>{high:g} {unit}</div>')


def arrow(lat, lon, u, v, length, colour):
    """A line pointing where the water flows. `length` is degrees per m/s."""
    squash = np.cos(np.radians(lat))  # keeps the angle right on a Mercator map
    dx, dy = u * length, v * length
    tip = (lat + dy * squash, lon + dx)
    barbs = [(tip[0] + squash * 0.35 * (-dy * np.cos(a) - dx * np.sin(a)),
              tip[1] + 0.35 * (-dx * np.cos(a) + dy * np.sin(a))) for a in (0.5, -0.5)]
    return folium.PolyLine([[(lat, lon), tip], [barbs[0], tip, barbs[1]]],
                           color=colour, weight=2)


def show_map(layer, center, zoom, key):
    base = folium.Map(location=center, zoom_start=zoom)
    return st_folium(base, center=center, zoom=zoom, feature_group_to_add=layer, height=520,
                     use_container_width=True, returned_objects=["last_clicked"], key=key)


@st.cache_data
def load_goflow():
    with np.load(GOFLOW_FILE) as data:
        return {name: data[name] for name in data.files}


def goflow_view():
    st.write("Surface currents that the GOFLOW neural network inferred from GOES-East "
             "thermal images of the Gulf Stream.")
    st.info("Archived output from 13 April 2023, published with the paper. This is not live.")
    data = load_goflow()
    times = list(data["times"])
    hour = st.select_slider("Time (UTC)", times)
    u, v = (data[name][times.index(hour)].astype(float) for name in ("u", "v"))
    lat, lon = data["lat"], data["lon"]
    bounds = [[float(lat[0]), float(lon[0])], [float(lat[-1]), float(lon[-1])]]

    layer = folium.FeatureGroup()
    overlay(np.hypot(u, v), bounds, 0, MAX_SPEED, SPEED_STOPS).add_to(layer)
    for i in range(10, len(lat), 20):
        for j in range(10, len(lon), 20):
            if np.hypot(u[i, j], v[i, j]) > 0.15:  # False for NaN
                arrow(float(lat[i]), float(lon[j]), float(u[i, j]), float(v[i, j]),
                      0.5, "#111111").add_to(layer)
    show_map(layer, (39.0, -67.7), 5, "goflow_map")
    legend(0, MAX_SPEED, SPEED_STOPS, "m/s")
    st.caption(
        "Gaps are land or cloud: the method needs a clear view of the sea surface. "
        "Source: Lenain et al. (2026), [Nature Geoscience]"
        "(https://doi.org/10.1038/s41561-026-01943-0). Data: [Zenodo]"
        "(https://doi.org/10.5281/zenodo.15815704), CC BY 4.0, averaged here to a coarser grid.")


@st.cache_data(ttl=3600, max_entries=200, show_spinner="Fetching currents...")
def fetch_currents(lat, lon):
    return currents.live_grid(lat, lon)


def live_view():
    st.write("Click the sea to see the current there and around it.")
    point = st.session_state.get("sea_point", (36.0, -72.0))
    layer = folium.FeatureGroup()
    folium.CircleMarker(point, radius=5, color="#C62F36").add_to(layer)
    try:
        rows, when = fetch_currents(*point)
    except requests.RequestException:
        rows, when = [], None
        st.error("The ocean current service could not be reached. Try again shortly.")
    for row in rows:
        if row["u"] is not None:
            colour = colourise(np.array([[np.hypot(row["u"], row["v"])]]), 0, MAX_SPEED,
                               SPEED_STOPS)[0, 0, :3]
            arrow(row["lat"], row["lon"], row["u"], row["v"], 0.35,
                  "#%02x%02x%02x" % tuple(colour)).add_to(layer)

    if rows:
        here = rows[len(rows) // 2]
        if here["u"] is None:
            st.warning("No current data at this point. It may be on land.")
        else:
            speed, heading = st.columns(2)
            speed.metric("Speed at the point", f"{np.hypot(here['u'], here['v']):.2f} m/s")
            towards = np.degrees(np.arctan2(here["u"], here["v"])) % 360
            heading.metric("Flowing towards", f"{towards:.0f}° from north")
    clicked = show_map(layer, point, 6, "live_map")
    legend(0, MAX_SPEED, SPEED_STOPS, "m/s")
    last = (clicked or {}).get("last_clicked")
    if last:
        new = (round(last["lat"], 2), round((last["lng"] + 180) % 360 - 180, 2))
        if new != point:
            st.session_state.sea_point = new
            st.rerun()
    st.caption(
        (f"Model time {when} UTC. " if when else "") +
        "This is a numerical ocean model (about 8 km, including tides), not GOFLOW, and it is "
        "less accurate near coasts. Not for navigation. [Open-Meteo](https://open-meteo.com/) "
        "with MeteoFrance SMOC currents, generated using E.U. Copernicus Marine Service "
        "Information ([doi](https://doi.org/10.48670/moi-00016)).")


@st.cache_data(ttl=3600, show_spinner="Fetching currents...")
def fetch_regional(region):
    return currents.latest_regional(region)


def regional_view():
    st.write("Surface currents for the whole world or one region, worked out from satellite "
             "measurements of sea surface height.")
    region = st.radio("Region", ["World", *BOXES], horizontal=True, key="ocean_region")
    try:
        u, v, lats, lons, day, saved = fetch_regional(region)
    except requests.RequestException:
        st.error("NOAA's current service could not be reached. Try again shortly.")
        return
    st.info(f"Satellite altimetry for {day}. It updates daily, and this is not GOFLOW.")
    if saved:
        st.warning(SAVED_NOTE)
    south, north, west, east = BOXES.get(region, currents.WORLD)
    half = float(lats[1] - lats[0]) / 2  # half a cell, so pixels sit on their centres
    bounds = [[float(lats[0]) - half, float(lons[0]) - half],
              [float(lats[-1]) + half, float(lons[-1]) + half]]
    layer = folium.FeatureGroup()
    overlay(np.hypot(u, v), bounds, 0, MAX_SPEED, SPEED_STOPS).add_to(layer)
    every = 6 if region == "World" else 10  # about 5 degrees for the world, else 2
    for i in range(every // 2, len(lats), every):
        for j in range(every // 2, len(lons), every):
            if np.hypot(u[i, j], v[i, j]) > 0.15:  # False for NaN
                arrow(float(lats[i]), float(lons[j]), float(u[i, j]), float(v[i, j]),
                      3.0 if region == "World" else 1.5, "#111111").add_to(layer)
    center = (10, 0) if region == "World" else ((south + north) / 2, (west + east) / 2)
    show_map(layer, center, 2 if region == "World" else 3, f"regional_{region}")
    legend(0, MAX_SPEED, SPEED_STOPS, "m/s")
    st.caption(
        "Gaps are land, missing data, and the band within 5° of the equator, where this "
        "method does not work. It leaves out wind-driven and tidal flow and is poor near "
        "coasts, and it stops at 65° north and south. Near real time geostrophic currents from "
        "[NOAA AOML](https://cwcgom.aoml.noaa.gov/erddap/info/miamicurrents/index.html). "
        "Not for navigation.")


@st.cache_data(ttl=3600, show_spinner="Fetching sea temperatures...")
def fetch_anomaly():
    return currents.latest_sst_anomaly()


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def fetch_roni():
    return currents.roni()


def enso_view():
    st.write("El Niño and La Niña are unusually warm or cool water in the central and eastern "
             "tropical Pacific. The black box is the Niño 3.4 region used to track them.")
    index = None
    try:
        index = fetch_roni()
    except requests.RequestException:
        st.error("NOAA's El Niño index could not be reached.")
    else:
        latest = index.iloc[-1]
        st.metric(f"Relative Oceanic Niño Index, {latest.SEAS} {latest.YR}",
                  f"{latest.ANOM:+.2f} °C")
        st.write(f"That season is on the **{currents.phase(latest.ANOM)}** side of NOAA's "
                 "±0.5 °C thresholds. NOAA declares an episode only when this lasts.")
    try:
        grid, bounds, day, saved = fetch_anomaly()
    except requests.RequestException:
        st.error("The sea temperature service could not be reached.")
    else:
        if saved:
            st.warning(SAVED_NOTE)
        layer = folium.FeatureGroup()
        overlay(grid, bounds, -MAX_ANOMALY, MAX_ANOMALY, ANOMALY_STOPS).add_to(layer)
        folium.Rectangle([(-5, 190), (5, 240)], color="#000000", fill=False).add_to(layer)
        show_map(layer, (0, 200), 2, "enso_map")
        legend(-MAX_ANOMALY, MAX_ANOMALY, ANOMALY_STOPS, "°C from normal")
        st.caption(f"NOAA Coral Reef Watch sea surface temperature anomaly for {day}, at 1° "
                   "spacing, from [PacIOOS](https://pae-paha.pacioos.hawaii.edu/erddap/info/"
                   "dhw_5km/index.html).")
    if index is not None:
        recent = index.tail(120)
        st.subheader("Last ten years")
        st.line_chart(pd.DataFrame({"Index (°C)": recent.ANOM.to_numpy()},
                                   index=pd.to_datetime(
                                       {"year": recent.YR, "day": 1, "month": [
                                           "DJF JFM FMA MAM AMJ MJJ JJA JAS ASO SON OND NDJ"
                                           .split().index(s) + 1 for s in recent.SEAS]})
                                   .to_numpy()))
    st.caption("Index: [NOAA Climate Prediction Center]"
               "(https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso_advisory/ensodisc.shtml).")


VIEWS = {"GOFLOW: Gulf Stream": goflow_view, "Live currents": live_view,
         "Regional maps": regional_view,
         "El Niño / La Niña": enso_view}


def ocean_page():
    VIEWS[st.radio("View", list(VIEWS), horizontal=True)]()
