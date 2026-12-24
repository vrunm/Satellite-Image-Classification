"""Fetch a clear summer Sentinel-2 chip from the Earth Search STAC catalogue."""
from datetime import date

import numpy as np
import rasterio
import requests
from rasterio.windows import Window
from rasterio.warp import transform

from satapp.landcover.classes import SIZE

SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"
ATTRIBUTION = "Contains modified Copernicus Sentinel data, via Element84 Earth Search"
# Scene classification values that make a chip unusable: no data, defective,
# cloud shadow, medium and high probability cloud, cirrus, snow.
BAD_SCL = [0, 1, 3, 8, 9, 10, 11]


class NoImagery(Exception):
    pass


def normalise_longitude(lon):
    return (lon + 180) % 360 - 180


def summer(today):
    """The latest May-September that has started. Winter scenes have bare fields,
    low sun and snow, which the model handles badly."""
    year = today.year if today.month >= 6 else today.year - 1
    return f"{year}-05-01T00:00:00Z/{year}-09-30T23:59:59Z"


def find_scenes(lat, lon, limit=20):
    """Low-cloud summer scenes covering the point, least cloudy first."""
    response = requests.post(SEARCH_URL, timeout=30, json={
        "collections": ["sentinel-2-l2a"],
        "intersects": {"type": "Point", "coordinates": [lon, lat]},
        "datetime": summer(date.today()),
        "query": {"eo:cloud_cover": {"lt": 20}},
        "sortby": [{"field": "properties.eo:cloud_cover", "direction": "asc"}],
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


def looks_cloudy(chip):
    """Catch white cloud that the scene classification misses."""
    return (chip.min(axis=2) > 170).mean() > 0.2


def fetch_chip(lat, lon):
    """Return (uint8 array (64, 64, 3), scene date) for a clear summer scene."""
    lon = normalise_longitude(lon)
    for scene in find_scenes(lat, lon):
        assets = scene["assets"]
        scl = read_window(assets["scl"]["href"], lat, lon, SIZE)[0]
        if np.isin(scl, BAD_SCL).mean() > 0.05:
            continue
        chip = read_window(assets["visual"]["href"], lat, lon, SIZE).transpose(1, 2, 0)
        if looks_cloudy(chip):
            continue
        return chip, scene["properties"]["datetime"][:10]
    raise NoImagery("No clear summer Sentinel-2 image of this spot.")
