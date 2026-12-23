"""Ocean currents and El Nino data.

- Live currents: Open-Meteo Marine API (MeteoFrance SMOC, a numerical model).
  Free for non-commercial use: https://open-meteo.com/en/terms
- Sea surface temperature anomaly: NOAA OISST v2.1, from CoastWatch ERDDAP.
- Regional current maps: NOAA CoastWatch geostrophic currents from satellite
  altimetry.
- El Nino index: NOAA Climate Prediction Center's relative Oceanic Nino Index.
"""
import io

import numpy as np
import pandas as pd
import requests

from regions import BOXES

MARINE_URL = "https://marine-api.open-meteo.com/v1/marine"
SST_URL = ("https://coastwatch.pfeg.noaa.gov/erddap/griddap/ncdcOisst21NrtAgg.csvp"
           "?anom[(last)][(0.0)][(-60):4:(60)][(0):4:(359.875)]")
ALTIMETRY_URL = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/nesdisSSH1day.csvp"
WORLD = (-75, 75, -180, 180)  # south, north, west, east
EQUATOR_BAND = 5  # degrees; geostrophic currents are unreliable this close to the equator
RONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/RONI.ascii.txt"


def live_grid(lat, lon, half=2, step=0.3):
    """Current velocity on a square grid around the point.

    Returns (rows, time). Each row has lat, lon, and u (eastward) and v
    (northward) in m/s, which are None on land. The middle row is the point.
    """
    offsets = np.arange(-half, half + 1) * step
    lats = [round(float(np.clip(lat + dy, -89.9, 89.9)), 3) for dy in offsets for _ in offsets]
    lons = [round(float((lon + dx + 180) % 360 - 180), 3) for _ in offsets for dx in offsets]
    response = requests.get(MARINE_URL, timeout=30, params={
        "latitude": ",".join(map(str, lats)), "longitude": ",".join(map(str, lons)),
        "current": "ocean_current_velocity,ocean_current_direction",
    })
    response.raise_for_status()
    rows = []
    for y, x, item in zip(lats, lons, response.json()):
        speed = item["current"]["ocean_current_velocity"]  # km/h
        heading = item["current"]["ocean_current_direction"]  # flowing towards
        u = v = None
        if speed is not None and heading is not None:
            u = speed / 3.6 * np.sin(np.radians(heading))
            v = speed / 3.6 * np.cos(np.radians(heading))
        # Keep the requested longitude unwrapped so arrows stay next to the click.
        rows.append({"lat": y, "lon": lon + ((x - lon + 180) % 360 - 180), "u": u, "v": v})
    return rows, item["current"]["time"]


def sst_anomaly():
    """(grid, bounds, date): 1 degree anomalies, south row first, NaN on land.

    Longitudes run 0 to 360, which keeps the Pacific in one piece.
    """
    response = requests.get(SST_URL, timeout=60)
    response.raise_for_status()
    table = pd.read_csv(io.StringIO(response.text))
    table.columns = [name.split(" ")[0] for name in table.columns]
    grid = table.pivot(index="latitude", columns="longitude", values="anom")
    lats, lons = grid.index.to_numpy(), grid.columns.to_numpy()
    bounds = [[lats[0] - 0.5, 0], [lats[-1] + 0.5, 360]]
    return grid.to_numpy(), bounds, table["time"].iloc[0][:10]


def regional(region):
    """(u, v, lats, lons, date) in m/s for a region, south row first.

    NaN on land, where altimetry has no value, and near the equator.
    """
    south, north, west, east = BOXES.get(region, WORLD)
    step = 1 if region in BOXES else 2  # half the detail for the whole world
    window = f"[(last)][({south}):{step}:({north})][({west}):{step}:({east})]"
    response = requests.get(f"{ALTIMETRY_URL}?ugos{window},vgos{window}", timeout=120)
    response.raise_for_status()
    return parse_regional(response.text)


def parse_regional(text):
    table = pd.read_csv(io.StringIO(text))
    table.columns = [name.split(" ")[0] for name in table.columns]
    u, v = (table.pivot(index="latitude", columns="longitude", values=name)
            for name in ("ugos", "vgos"))
    lats, lons = u.index.to_numpy(), u.columns.to_numpy()
    equator = (np.abs(lats) < EQUATOR_BAND)[:, None]
    u, v = (np.where(equator, np.nan, grid.to_numpy()) for grid in (u, v))
    return u, v, lats, lons, table["time"].iloc[0][:10]


def phase(index):
    """NOAA's threshold for one season's index."""
    if index >= 0.5:
        return "El Niño"
    if index <= -0.5:
        return "La Niña"
    return "Neutral"


def roni():
    """Three-month index values as columns SEAS, YR, ANOM."""
    response = requests.get(RONI_URL, timeout=30)
    response.raise_for_status()
    return pd.read_csv(io.StringIO(response.text), sep=r"\s+")
