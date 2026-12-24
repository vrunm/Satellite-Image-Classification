"""Save the ocean maps the app shows, for it to use when a data server is down.

A dataset that cannot be fetched keeps the file already in --out.
"""
import argparse
import pathlib
import sys

import numpy as np
import requests

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from satapp.ocean import currents  # noqa: E402
from satapp.regions import BOXES  # noqa: E402


def save(out, name, fetch, keys, field):
    try:
        data = dict(zip(keys, fetch()))
    except requests.RequestException as error:
        body = error.response.text[:500] if error.response is not None else ""
        print(f"::warning::{name} not updated: {error} {body!r}")
        return
    if np.isnan(data[field]).all():
        print(f"::warning::{name} not updated: every value is missing")
        return
    for key in keys:
        if key != "date":
            data[key] = np.asarray(data[key], np.float32)
    np.savez_compressed(out / f"{name}.npz", **data)
    print(f"saved {name} for {data['date']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=pathlib.Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    for region in ["World", *BOXES]:
        save(out, currents.saved_name(region), lambda: currents.regional(region),
             ("u", "v", "lats", "lons", "date"), "u")
    save(out, "sst_anomaly", currents.sst_anomaly, ("grid", "bounds", "date"), "grid")
