"""Weather and features for the wildfire model, shared by training and the app.

Weather is gridMET (https://www.climatologylab.org/gridmet.html), read over
OPeNDAP and sampled at every 6th cell, about 0.25 degrees, contiguous US only.
"""
import datetime as dt
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

SERVER = "https://thredds.northwestknowledge.net/thredds/dodsC/"
EPOCH = dt.date(1979, 1, 1)  # day index 0 in the gridMET aggregations
# short name: (variable in the file, scale, offset)
VARIABLES = {
    "vpd": ("daily_mean_vapor_pressure_deficit", 0.01, 0),
    "tmmx": ("daily_maximum_temperature", 0.1, 220),
    "rmin": ("daily_minimum_relative_humidity", 0.1, 0),
    "vs": ("daily_mean_wind_speed", 0.1, 0),
    "pr": ("precipitation_amount", 0.1, 0),
    "erc": ("daily_mean_energy_release_component-g", 1.0, 0),
    "fm100": ("dead_fuel_moisture_100hr", 0.1, 0),
    "fm1000": ("dead_fuel_moisture_1000hr", 0.1, 0),
}
MISSING = 32767
ROWS, COLS, STEP = 98, 231, 0.25
NORTH, WEST = 49.4, -124.7666666  # centre of the first cell; row 0 is the north
HISTORY = 30  # days of weather behind each prediction
AHEAD = 7  # days the prediction covers
FEATURES = ["vpd7", "tmmx7", "rmin7", "vs7", "erc7", "fm100_7", "fm1000_7", "pr7", "pr30",
            "vpd30", "vs_max7", "season_sin", "season_cos", "lat", "lon", "usual_rate"]
# Overlay corners for a south-first copy of the grid.
BOUNDS = [[NORTH - (ROWS - 0.5) * STEP, WEST - STEP / 2],
          [NORTH + STEP / 2, WEST + (COLS - 0.5) * STEP]]


def day_index(date):
    return (date - EPOCH).days


def index_date(index):
    return EPOCH + dt.timedelta(days=int(index))


def get(url, timeout, attempts=5):
    """GET with retries: the server sometimes refuses connections."""
    for attempt in range(attempts):
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * 2 ** attempt)


def fetch_raw(name, first, last):
    """Packed values for day indexes first..last as (days, ROWS, COLS) uint16."""
    variable = VARIABLES[name][0]
    url = (f"{SERVER}agg_met_{name}_1979_CurrentYear_CONUS.nc.dods?{variable}.{variable}"
           f"[{first}:1:{last}][0:6:584][0:6:1385]")
    response = get(url, 300)
    # DAP2: a text header, then the length twice and each value as 4 big-endian bytes.
    body = response.content.split(b"\nData:\n", 1)[1]
    count = int.from_bytes(body[:4], "big")
    values = np.frombuffer(body, dtype=">u4", count=count, offset=8)
    return values.reshape(-1, ROWS, COLS).astype(np.uint16)


def decode(name, raw):
    _, scale, offset = VARIABLES[name]
    return np.where(raw == MISSING, np.nan, raw * np.float32(scale) + np.float32(offset))


def latest_day():
    """Index of the newest day gridMET has published."""
    response = get(f"{SERVER}agg_met_vpd_1979_CurrentYear_CONUS.nc.dds", 60)
    return int(response.text.split("day[day = ")[1].split("]")[0]) - 1


def fetch_recent():
    """({name: (HISTORY, ROWS, COLS) float32}, date of the newest day)."""
    last = latest_day()
    with ThreadPoolExecutor(4) as pool:
        raw = pool.map(lambda n: fetch_raw(n, last - HISTORY + 1, last), VARIABLES)
        weather = {name: decode(name, values) for name, values in zip(VARIABLES, raw)}
    return weather, index_date(last)


def mid_month(date):
    """Month index of the middle of the predicted week."""
    return (date + dt.timedelta(days=4)).month - 1


def features(weather, date, usual_rate):
    """(ROWS * COLS, len(FEATURES)) float32 matrix.

    weather: {name: (HISTORY, ROWS, COLS)} ending on `date`.
    usual_rate: (12, ROWS, COLS) historical share of weeks with fire, by month.
    """
    angle = 2 * np.pi * date.timetuple().tm_yday / 365.25
    lat = NORTH - STEP * np.arange(ROWS)[:, None] * np.ones(COLS)
    lon = WEST + STEP * np.arange(COLS)[None, :] * np.ones((ROWS, 1))
    week = {name: values[-7:].mean(axis=0) for name, values in weather.items()}
    columns = [week[n] for n in ("vpd", "tmmx", "rmin", "vs", "erc", "fm100", "fm1000")]
    columns += [weather["pr"][-7:].sum(axis=0), weather["pr"].sum(axis=0),
                weather["vpd"].mean(axis=0), weather["vs"][-7:].max(axis=0),
                np.full((ROWS, COLS), np.sin(angle)), np.full((ROWS, COLS), np.cos(angle)),
                lat, lon, usual_rate[mid_month(date)]]
    return np.stack(columns, axis=-1).reshape(-1, len(FEATURES)).astype(np.float32)


def land(weather):
    """Cells with complete weather, which is the contiguous US."""
    return np.all([np.isfinite(v).all(axis=0) for v in weather.values()], axis=0)
