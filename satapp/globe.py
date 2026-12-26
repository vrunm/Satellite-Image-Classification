"""The "Live Earth" page: a 3D globe (CesiumJS) with layers that can be switched.

Imagery and fire detections come straight from NASA GIBS to the browser. The
model and current layers are prepared here and embedded in the page. The street
map is OpenStreetMap, and a click gives a link to Google Street View, which needs no key.
"""
import base64
import datetime as dt
import io
import json

import numpy as np
import requests
import streamlit as st
from PIL import Image

from satapp.ocean import currents
from satapp.ocean.page import MAX_SPEED, SPEED_STOPS, colourise, fetch_regional, legend
from satapp.wildfire import page as fire
from satapp.wildfire import us as wf
from satapp.wildfire import worldwide as gf

CESIUM = "https://cdn.jsdelivr.net/npm/cesium@1.148.1/Build/Cesium/"
HEIGHT = 640


def image_layer(grid, bounds, top, stops):
    """A grid (south row first, NaN transparent) as a picture pinned to the globe.

    bounds: [[south, west], [north, east]] of the outer cell edges.
    """
    png = io.BytesIO()
    Image.fromarray(colourise(grid, 0, top, stops)[::-1]).save(png, "PNG", optimize=True)
    (south, west), (north, east) = bounds
    return {"url": "data:image/png;base64," + base64.b64encode(png.getvalue()).decode(),
            "west": max(west, -180), "south": max(south, -90),
            "east": min(east, 180), "north": min(north, 90)}


@st.cache_data(ttl=3 * 3600, show_spinner="Fetching live currents...")
def current_arrows():
    """[lat, lon, u, v] in m/s on a sparse worldwide grid, sea points only."""
    points = [(lat, lon) for lat in range(-60, 61, 12) for lon in range(-180, 180, 15)]
    arrows = []
    for start in range(0, len(points), 100):
        batch = points[start:start + 100]
        response = requests.get(currents.MARINE_URL, timeout=30, params={
            "latitude": ",".join(str(p[0]) for p in batch),
            "longitude": ",".join(str(p[1]) for p in batch),
            "current": "ocean_current_velocity,ocean_current_direction"})
        response.raise_for_status()
        for (lat, lon), item in zip(batch, response.json()):
            speed = item["current"]["ocean_current_velocity"]  # km/h
            heading = item["current"]["ocean_current_direction"]  # flowing towards
            if speed is not None and heading is not None:
                u = speed / 3.6 * np.sin(np.radians(heading))
                v = speed / 3.6 * np.cos(np.radians(heading))
                arrows.append([lat, lon, round(float(u), 3), round(float(v), 3)])
    return arrows


@st.cache_data(ttl=600, show_spinner=False)  # also remembers an outage, so reruns do not wait
def current_map():
    """(layer, note) for the NOAA speed map."""
    try:
        u, v, lats, lons, day, saved = fetch_regional("World")
    except requests.RequestException:
        return None, ("The ocean current speed map is empty: NOAA's current server cannot be reached "
                      "and no saved copy exists yet.")
    half = float(lats[1] - lats[0]) / 2
    bounds = [[float(lats[0]) - half, float(lons[0]) - half],
              [float(lats[-1]) + half, float(lons[-1]) + half]]
    note = f"Current speed map: satellite altimetry for {day}" + (", saved copy." if saved else ".")
    return image_layer(np.hypot(u, v), bounds, MAX_SPEED, SPEED_STOPS), note


def fire_risk():
    """(layers, notes): the latest forecast from each published model."""
    layers, notes = [], []
    errors = (requests.RequestException, ValueError, IndexError, AssertionError)
    try:
        probability, date = fire.latest_prediction()
    except errors:
        notes.append("Fire risk for the United States could not be computed.")
    else:
        layers.append(image_layer(np.where(probability >= 0.02, probability, np.nan)[::-1],
                                  wf.BOUNDS, fire.TOP, fire.STOPS))
        notes.append(f"US fire risk: {fire.week_text(date)}.")
    try:
        weather, date = fire.recent_weather()
    except errors:
        notes.append("Fire risk outside the United States could not be computed.")
    else:
        for region in fire.global_regions():
            probability = fire.predict_region(region, weather, date)
            layers.append(image_layer(np.where(probability >= 0.02, probability, np.nan),
                                      gf.bounds(region), fire.TOP, fire.STOPS))
        notes.append(f"Fire risk elsewhere: {fire.week_text(date)}. "
                     "No model for Europe, Russia, Greenland or Antarctica.")
    return layers, notes


PAGE = """<!doctype html>
<meta charset="utf-8">
<link rel="stylesheet" href="__CESIUM__Widgets/widgets.css">
<style>
  html, body, #globe { margin: 0; height: __HEIGHT__px; overflow: hidden; background: #000; }
  #panel { position: absolute; top: 8px; left: 8px; z-index: 1; padding: 8px 10px;
    border-radius: 6px; background: rgba(20, 22, 28, 0.82); color: #fff;
    font: 13px/1.7 sans-serif; max-width: 230px; }
  #panel label { display: block; cursor: pointer; }
  #street { margin-top: 4px; }
  #street a { color: #8ecbff; }
  #when { font-size: 11px; line-height: 1.4; opacity: 0.8; margin-top: 4px; }
</style>
<div id="globe"></div>
<div id="panel"><div id="switches"></div><div id="street"></div><div id="when"></div></div>
<script>
window.CESIUM_BASE_URL = "__CESIUM__";
// Streamlit puts this page in a srcdoc frame, where Cesium takes its own worker names for
// cross-origin URLs and writes `import "name";`, which never loads. Give those the full path.
const NativeBlob = window.Blob;
window.Blob = class extends NativeBlob {
  constructor(parts, options) {
    super(parts && parts.map(part => typeof part === "string"
      ? part.replace(/^import "([A-Za-z0-9]+)";$/, 'import "__CESIUM__Workers/$1.js";')
      : part), options);
  }
};
</script>
<script src="__CESIUM__Cesium.js"></script>
<script>
const data = __DATA__;
const when = document.getElementById("when");
if (!window.Cesium) {
  when.textContent = "The 3D library could not be loaded.";
  throw new Error("Cesium missing");
}
const viewer = new Cesium.Viewer("globe", {
  baseLayer: false, baseLayerPicker: false, geocoder: false, sceneModePicker: false,
  navigationHelpButton: false, animation: false, timeline: false, selectionIndicator: false,
  infoBox: false, requestRenderMode: true });
window.viewer = viewer;
const layers = viewer.imageryLayers;
const GIBS = "https://gibs.earthdata.nasa.gov/";

function tiles(path, level, extension) {
  return layers.addImageryProvider(new Cesium.UrlTemplateImageryProvider({
    url: GIBS + "wmts/epsg3857/best/" + path + "/GoogleMapsCompatible_Level" + level
      + "/{z}/{y}/{x}." + extension,
    maximumLevel: level, credit: "NASA GIBS" }));
}
function pictures(list) {
  return list.map(item => {
    const rectangle = Cesium.Rectangle.fromDegrees(item.west, item.south, item.east, item.north);
    const layer = Cesium.ImageryLayer.fromProviderAsync(
      Cesium.SingleTileImageryProvider.fromUrl(item.url, { rectangle }), {});
    layers.add(layer);
    layer.readyEvent.addEventListener(() => viewer.scene.requestRender());
    return layer;
  });
}
function addSwitch(name, items, on) {
  if (!items.length) return;
  const label = document.createElement("label");
  const box = document.createElement("input");
  box.type = "checkbox";
  box.checked = on;
  const apply = () => { items.forEach(i => i.show = box.checked); viewer.scene.requestRender(); };
  box.onchange = apply;
  label.append(box, " " + name);
  document.getElementById("switches").append(label);
  apply();
}

tiles("BlueMarble_ShadedRelief_Bathymetry/default", 8, "jpeg");
const daily = [tiles("VIIRS_NOAA20_CorrectedReflectance_TrueColor/default/" + data.date, 9, "jpg")];
// Added here to cover the daily picture and stay under the data layers.
const streets = [layers.addImageryProvider(new Cesium.UrlTemplateImageryProvider({
  url: "https://tile.openstreetmap.org/{z}/{x}/{y}.png", maximumLevel: 19,
  credit: new Cesium.Credit("© OpenStreetMap contributors", true) }))];
const speed = pictures(data.speed);
const risk = pictures(data.risk);
const clouds = ["GOES-East_ABI", "GOES-West_ABI", "Himawari_AHI"].map(satellite => {
  const layer = tiles(satellite + "_Band13_Clean_Infrared/default/default", 6, "png");
  layer.alpha = 0.6;
  return layer;
});
// NASA draws fixed-size dots, so ask for twice the pixels of a tile to halve them.
const fires = data.fireDays.map(day => layers.addImageryProvider(
  new Cesium.UrlTemplateImageryProvider({
    url: GIBS + "wms/epsg3857/best/wms.cgi?SERVICE=WMS&VERSION=1.1.1&REQUEST=GetMap&STYLES="
      + "&LAYERS=VIIRS_NOAA20_Thermal_Anomalies_375m_All&SRS=EPSG:3857&FORMAT=image/png"
      + "&TRANSPARENT=TRUE&WIDTH=512&HEIGHT=512&TIME=" + day
      + "&BBOX={westProjected},{southProjected},{eastProjected},{northProjected}",
    tilingScheme: new Cesium.WebMercatorTilingScheme(), maximumLevel: 8,
    credit: "NASA FIRMS" })));

const arrows = data.arrows.map(([lat, lon, u, v]) => {
  const speed = Math.hypot(u, v);
  const length = 3 + 4 * Math.min(speed, 1.5);  // degrees, so slow water still shows
  const tipLat = lat + length * v / (speed || 1);
  const tipLon = lon + length * u / (speed || 1) / Math.cos(lat * Math.PI / 180);
  const colour = data.stops[Math.min(data.stops.length - 1,
    Math.floor(speed / data.maxSpeed * data.stops.length))];
  return viewer.entities.add({ polyline: {
    positions: Cesium.Cartesian3.fromDegreesArrayHeights([lon, lat, 30000, tipLon, tipLat, 30000]),
    width: 9, material: new Cesium.PolylineArrowMaterialProperty(
      Cesium.Color.fromCssColorString(speed < 0.3 ? "#7fd4ff" : colour)) } });
});

addSwitch("Daily satellite picture", daily, true);
addSwitch("Street map", streets, false);
addSwitch("Clouds (infrared, latest)", clouds, false);
addSwitch("Active fires", fires, true);
addSwitch("Fire risk forecast", risk, true);
addSwitch("Live current arrows", arrows, true);
addSwitch("Current speed map", speed, true);

const camera = viewer.camera;
try {
  const kept = JSON.parse(sessionStorage.getItem("globe-camera"));
  camera.setView(kept ? {
    destination: Cesium.Cartesian3.fromRadians(kept[0], kept[1], kept[2]),
    orientation: { heading: kept[3], pitch: kept[4], roll: 0 } }
    : { destination: Cesium.Cartesian3.fromDegrees(70, 15, 20000000) });
  camera.moveEnd.addEventListener(() => {
    const c = camera.positionCartographic;
    sessionStorage.setItem("globe-camera", JSON.stringify(
      [c.longitude, c.latitude, c.height, camera.heading, camera.pitch]));
  });
} catch (error) { console.warn(error); }

// A link, not an embedded view: Google needs an API key to show Street View inside a page.
const street = document.getElementById("street");
street.textContent = "For Street View, turn on Street map, zoom in and click a street.";
viewer.screenSpaceEventHandler.setInputAction(event => {
  const point = camera.pickEllipsoid(event.position);
  if (!point) return;
  if (camera.positionCartographic.height > 10000) {
    street.textContent = "Zoom in closer, then click for Street View.";
    return;
  }
  const place = Cesium.Cartographic.fromCartesian(point);
  const link = document.createElement("a");
  link.href = "https://www.google.com/maps/@?api=1&map_action=pano&viewpoint="
    + Cesium.Math.toDegrees(place.latitude).toFixed(6) + ","
    + Cesium.Math.toDegrees(place.longitude).toFixed(6);
  link.target = "_blank";
  link.rel = "noopener";
  link.textContent = "Open Street View here ↗";
  street.replaceChildren(link);
}, Cesium.ScreenSpaceEventType.LEFT_CLICK);

const lines = ["Daily picture: " + data.date, "Fires: " + data.fireDays.join(" and ") + " (UTC)"];
when.innerText = lines.join("\\n");
fetch(GIBS + "wmts/epsg3857/best/GOES-East_ABI_Band13_Clean_Infrared/default/default/"
      + "GoogleMapsCompatible_Level6/0/0/0.png").then(reply => {
  const time = reply.headers.get("layer-time-actual");
  if (time) when.innerText = lines.concat("Clouds: " + time).join("\\n");
}).catch(error => console.warn(error));
</script>
"""


def globe_html(date, fire_days, speed, risk, arrows):
    data = {"date": date, "fireDays": fire_days, "speed": speed, "risk": risk,
            "arrows": arrows, "stops": SPEED_STOPS, "maxSpeed": MAX_SPEED}
    return (PAGE.replace("__CESIUM__", CESIUM).replace("__HEIGHT__", str(HEIGHT))
            .replace("__DATA__", json.dumps(data)))


def globe_page():
    st.write("Drag to spin the globe and scroll to zoom. Switch layers in the box at its top left. "
             "For Street View, switch on **Street map**, zoom in and click a street, then follow the "
             "link in that box.")
    today = dt.datetime.now(dt.timezone.utc).date()
    day = st.date_input("Day for the satellite picture and fires", today - dt.timedelta(days=1),
                        min_value=today - dt.timedelta(days=60), max_value=today)
    with_risk = st.toggle("Add the fire risk forecast (takes a minute or two)")
    notes = []
    try:
        arrows = current_arrows()
    except requests.RequestException:
        arrows = []
        notes.append("Live current arrows are missing: the current service could not be reached.")
    speed, note = current_map()
    notes.append(note)
    risk = []
    if with_risk:
        risk, risk_notes = fire_risk()
        notes += risk_notes
    fire_days = sorted({str(day), str(min(day + dt.timedelta(days=1), today))})
    st.iframe(globe_html(str(day), fire_days, [speed] if speed else [], risk, arrows),
              height=HEIGHT)
    if risk:
        legend(0, fire.TOP, fire.STOPS, "or higher: modelled chance of a detected fire")
    legend(0, MAX_SPEED, SPEED_STOPS, "m/s current speed")
    for text in notes:
        st.caption(text)
    st.caption(
        "Pictures and fire detections are hours old, not instant. Today's picture has gaps until "
        "the satellite has passed. Street View is not live: it is Google's photos, taken months or "
        "years ago, and many places have none. Frequent cloud pictures cover the Americas and Asia-Pacific "
        "only, not Europe, Africa or much of India. Fire dots are heat detections, including farm "
        "burns and industry. Not for safety decisions or navigation. Sources: "
        "[NASA GIBS](https://www.earthdata.nasa.gov/engage/open-data-services-software/earthdata-developer-portal/gibs-api) "
        "and FIRMS, [Open-Meteo](https://open-meteo.com/) (model currents, non-commercial use), "
        "NOAA AOML, [OpenStreetMap](https://www.openstreetmap.org/copyright) (street map).")
