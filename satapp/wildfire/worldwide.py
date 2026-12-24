"""Weather and features for the fire models outside the US.

Weather is NASA POWER's daily files on Amazon S3, on a grid of 0.5 by 0.625
degrees. The app reads the near real time product (GEOS-IT, from 2020). Longer
training series come from MERRA-2.
"""
import datetime as dt
from concurrent.futures import ThreadPoolExecutor

import numcodecs
import numpy as np
import requests

from satapp.regions import FIRE_BOXES as BOXES

BUCKET = "https://nasa-power.s3.us-west-2.amazonaws.com/"
VARIABLES = ["T2M_MAX", "RH2M", "WS10M", "PRECTOTCORR", "GWETTOP"]
# Loose limits that catch a wrong decoding, not real extremes.
PLAUSIBLE = {"T2M_MAX": (-90, 65), "RH2M": (0, 101), "WS10M": (0, 80),
             "PRECTOTCORR": (0, 3000), "GWETTOP": (0, 1.01)}
CELL = 0.25  # degrees, the cells a prediction is made for
HISTORY, AHEAD = 30, 7
FEATURES = ["tmax7", "rh7", "ws7", "ws_max7", "soil7", "rain7", "rain30", "rh30", "tmax30",
            "season_sin", "season_cos", "lat", "lon", "usual_rate"]


def grid(region):
    """Cell centre latitudes (south first) and longitudes."""
    south, north, west, east = BOXES[region]
    return (np.arange(south + CELL / 2, north, CELL),
            np.arange(west + CELL / 2, east, CELL))


def bounds(region):
    south, north, west, east = BOXES[region]
    return [[south, west], [north, east]]


def weather_index(lats, lons):
    """Nearest POWER grid row and column."""
    return (np.rint((np.asarray(lats) + 90) / 0.5).astype(int),
            np.rint((np.asarray(lons) + 180) / 0.625).astype(int) % 576)


def get(url, missing_ok=False):
    for attempt in range(5):
        try:
            response = requests.get(url, timeout=120)
            if missing_ok and response.status_code == 404:
                return None
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == 4:
                raise


class Store:
    """One POWER daily zarr store, read over plain HTTPS."""

    def __init__(self, product, layout):
        self.url = (f"{BUCKET}{product}/{layout}/"
                    f"power_{product}_daily_{layout}_utc.zarr/")
        self.meta = get(self.url + ".zmetadata").json()["metadata"]
        units = self.meta["time/.zattrs"]["units"]  # "days since YYYY-MM-DD 00:00:00"
        self.base = dt.date.fromisoformat(units.split()[2])
        first = self.chunk("time", "0")
        assert first[0] == 0, "time no longer counts from the base date"

    def chunk(self, name, key):
        """A decoded chunk, or None if the store does not have it."""
        array = self.meta[f"{name}/.zarray"]
        response = get(f"{self.url}{name}/{key}", missing_ok=True)
        if response is None:
            return None
        data = response.content
        if array["compressor"]:
            data = numcodecs.get_codec(dict(array["compressor"])).decode(data)
        filters = array.get("filters") or []
        dtype = filters[-1].get("astype", array["dtype"]) if filters else array["dtype"]
        values = np.frombuffer(data, dtype)
        for spec in reversed(filters):
            values = numcodecs.get_codec(dict(spec)).decode(values)
        return np.asarray(values).reshape(array["chunks"])


def clean(name, values):
    values = np.asarray(values, np.float32)
    values = np.where(values <= -990, np.nan, values)
    low, high = PLAUSIBLE[name]
    good = values[np.isfinite(values)]
    assert good.size and low <= good.min() and good.max() <= high, (
        f"{name} is outside {low}..{high}: check the decoding")
    return values


def series(store, name, rows, cols, first, last):
    """(days, cells) for dates first..last from a temporal store."""
    size_t, size_y, size_x = store.meta[f"{name}/.zarray"]["chunks"]
    t0, t1 = (first - store.base).days, (last - store.base).days
    out = np.full((t1 - t0 + 1, len(rows)), np.nan, np.float32)
    tiles = sorted(set(zip(rows // size_y, cols // size_x)))

    def load(job):
        t, (y, x) = job
        block = store.chunk(name, f"{t}.{y}.{x}")
        if block is None:
            return
        cells = np.flatnonzero((rows // size_y == y) & (cols // size_x == x))
        start, stop = max(t0, t * size_t), min(t1 + 1, (t + 1) * size_t)
        out[start - t0:stop - t0, cells] = block[start - t * size_t:stop - t * size_t,
                                                 rows[cells] % size_y, cols[cells] % size_x]

    jobs = [(t, tile) for t in range(t0 // size_t, t1 // size_t + 1) for tile in tiles]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(load, jobs))
    return clean(name, out)


def fetch_recent(today=None):
    """({name: (HISTORY, 361, 576) float16}, date of the newest day), worldwide."""
    store = Store("geosit", "spatial")
    last = ((today or dt.date.today()) - store.base).days
    for _ in range(20):
        if store.chunk("T2M_MAX", f"{last}.0.0") is not None:
            break
        last -= 1
    else:
        raise ValueError("No recent weather")

    def load(job):
        name, t = job
        block = store.chunk(name, f"{t}.0.0")
        if block is None:
            raise ValueError(f"Missing {name} for day {t}")
        return clean(name, block[0]).astype(np.float16)

    days = range(last - HISTORY + 1, last + 1)
    with ThreadPoolExecutor(8) as pool:
        values = list(pool.map(load, [(n, t) for n in VARIABLES for t in days]))
    weather = {n: np.stack(values[i * HISTORY:(i + 1) * HISTORY]) for i, n in enumerate(VARIABLES)}
    return weather, store.base + dt.timedelta(days=last)


def mid_month(date):
    return (date + dt.timedelta(days=4)).month - 1


def features(weather, date, lats, lons, usual):
    """(cells, len(FEATURES)). weather: {name: (HISTORY, cells)} ending on `date`;
    usual: (cells,) share of weeks with fire in the predicted month."""
    angle = 2 * np.pi * date.timetuple().tm_yday / 365.25
    w = {n: np.asarray(v, np.float32) for n, v in weather.items()}
    week = {n: v[-7:] for n, v in w.items()}
    ones = np.ones(len(lats), np.float32)
    columns = [week["T2M_MAX"].mean(0), week["RH2M"].mean(0), week["WS10M"].mean(0),
               week["WS10M"].max(0), week["GWETTOP"].mean(0), week["PRECTOTCORR"].sum(0),
               w["PRECTOTCORR"].sum(0), w["RH2M"].mean(0), w["T2M_MAX"].mean(0),
               ones * np.sin(angle), ones * np.cos(angle), lats, lons, usual]
    return np.stack(columns, axis=1).astype(np.float32)
