"""Fetch a recent cloud-free Sentinel-2 chip from the Earth Search STAC catalogue."""
from datetime import date, timedelta

import numpy as np
import rasterio
import requests
from rasterio.windows import Window
from rasterio.warp import transform

from landcover import SIZE

SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"
ATTRIBUTION = "Contains modified Copernicus Sentinel data, via Element84 Earth Search"
# Scene classification values that make a chip unusable: no data, defective,
# cloud shadow, medium and high probability cloud, cirrus.
BAD_SCL = [0, 1, 3, 8, 9, 10]
# "visual" is ESA's true-colour image. "bands" rescales the raw red, green and
# blue reflectance to the 0-2750 range.
RENDERINGS = ("visual", "bands")


class NoImagery(Exception):
    pass


def normalise_longitude(lon):
    return (lon + 180) % 360 - 180


def find_scenes(lat, lon, days=365, limit=12):
    """Recent low-cloud scenes covering the point, newest first."""
    since = date.today() - timedelta(days=days)
    response = requests.post(SEARCH_URL, timeout=30, json={
        "collections": ["sentinel-2-l2a"],
        "intersects": {"type": "Point", "coordinates": [lon, lat]},
        "datetime": f"{since}T00:00:00Z/{date.today()}T23:59:59Z",
        "query": {"eo:cloud_cover": {"lt": 20}},
        "sortby": [{"field": "properties.datetime", "direction": "desc"}],
        "limit": limit,
    })
    response.raise_for_status()
    return response.json()["features"]


def read_window(href, lat, lon, size, indexes=None):
    """Square window centred on the point, in the scene's own UTM grid.

    `size` is in 10 m pixels; coarser files are resampled to match.
    """
    with rasterio.open(href) as src:
        x, y = transform("EPSG:4326", src.crs, [lon], [lat])
        pixels = size * 10 / src.res[0]
        col, row = ~src.transform * (x[0], y[0])
        window = Window(round(col - pixels / 2), round(row - pixels / 2), pixels, pixels)
        indexes = indexes or list(range(1, src.count + 1))
        return src.read(indexes, window=window, boundless=True, fill_value=0,
                        out_shape=(len(indexes), size, size))


def render(assets, lat, lon, rendering):
    if rendering == "visual":
        data = read_window(assets["visual"]["href"], lat, lon, SIZE)
    else:
        bands = [read_window(assets[name]["href"], lat, lon, SIZE)[0]
                 for name in ("red", "green", "blue")]
        data = np.clip(np.stack(bands) / 2750 * 255, 0, 255).astype(np.uint8)
    return data.transpose(1, 2, 0)


def fetch_chip(lat, lon, rendering="visual"):
    """Return (uint8 array (64, 64, 3), scene date) for the newest clear scene."""
    lon = normalise_longitude(lon)
    for scene in find_scenes(lat, lon):
        assets = scene["assets"]
        scl = read_window(assets["scl"]["href"], lat, lon, SIZE)[0]
        if np.isin(scl, BAD_SCL).mean() > 0.05:
            continue
        chip = render(assets, lat, lon, rendering)
        return chip, scene["properties"]["datetime"][:10]
    raise NoImagery("No cloud-free Sentinel-2 image of this spot in the past year.")
