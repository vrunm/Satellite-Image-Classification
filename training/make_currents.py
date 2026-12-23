"""Cut the published GOFLOW output down to the small file the app ships.

Input: preds_lgt_0.2_GOES_2023.nc from https://doi.org/10.5281/zenodo.15815704
(CC BY 4.0, 1.1 GB). Needs netCDF4.

    python training/make_currents.py preds_lgt_0.2_GOES_2023.nc
"""
import datetime as dt
import pathlib
import sys

import netCDF4
import numpy as np

OUT = pathlib.Path(__file__).resolve().parent.parent / "ocean_data" / "goflow_gulfstream.npz"
BLOCK = 2  # average 2x2 cells, 0.02 to 0.04 degrees (about 4 km)


def coarsen(field):
    """Block mean ignoring NaN; a block needs at least half its cells."""
    h, w = field.shape
    blocks = field.reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK)
    count = np.isfinite(blocks).sum(axis=(1, 3))
    mean = np.nansum(blocks, axis=(1, 3)) / np.maximum(count, 1)
    return np.where(count >= BLOCK * BLOCK / 2, mean, np.nan).astype(np.float16)


def main(path):
    with netCDF4.Dataset(path) as src:
        seconds = np.asarray(src["time"][:], dtype=float)
        # One frame per hour from the roughly five-minute series.
        frames = [int(np.abs(seconds - t).argmin())
                  for t in np.arange(seconds[0], seconds[-1] + 1, 3600)]
        u, v = [], []
        for i in frames:
            temperature = np.ma.filled(src["BT"][i], np.nan)
            unusable = ~np.isfinite(temperature) | (temperature == 0)  # land or cloud
            for name, out in (("U", u), ("V", v)):
                out.append(coarsen(np.where(unusable, np.nan, np.ma.filled(src[name][i], np.nan))))
        lat, lon = (coarse_axis(np.asarray(src[name][:])) for name in ("lat", "lon"))
    times = [(dt.datetime(2000, 1, 1) + dt.timedelta(seconds=seconds[i])).strftime("%H:%M")
             for i in frames]
    OUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUT, u=np.stack(u), v=np.stack(v), lat=lat, lon=lon, times=times)
    print(OUT, OUT.stat().st_size, "bytes", times)


def coarse_axis(values):
    return values.reshape(-1, BLOCK).mean(axis=1)


if __name__ == "__main__":
    main(sys.argv[1])
