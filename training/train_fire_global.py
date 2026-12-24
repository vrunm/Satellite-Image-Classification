"""Train one fire model for each region outside the US.

Labels: NASA FIRMS VIIRS (S-NPP) vegetation fire detections, worldwide.
Trained on MERRA-2 weather 2012-2022, stopped early on MERRA-2 2023 and tested
on GEOS-IT 2024-2025, which is the weather the app uses. (POWER's GEOS-IT files
have no data for 2020, 2021 or 2023.)

A region is saved only if it beats the usual rate for the cell and month on
both average precision and Brier score in every test year.
Meant for the "Train global fire models" workflow: it downloads about 6 GB.
"""
import argparse
import datetime as dt
import io
import json
import pathlib
import sys
import zipfile

import numpy as np
import onnxruntime as ort
import pandas as pd
import requests
from matplotlib.path import Path
from skl2onnx import to_onnx
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from satapp.wildfire import worldwide as gf  # noqa: E402
from satapp.regions import FIRE_BOXES as BOXES  # noqa: E402

ZIP = ("https://firms.modaps.eosdis.nasa.gov/data/country/zips/"
       "viirs-snpp_{y}_all_countries.zip")
COUNTRIES = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/"
             "geojson/ne_50m_admin_0_countries.geojson")
FIRST, END = dt.date(2012, 1, 1), dt.date(2025, 12, 31)
USUAL_YEARS = range(2012, 2023)
TEST_YEARS = (2024, 2025)
TRAIN_ROWS, TEST_ROWS = 3_000_000, 3_000_000


def land_mask(region, countries):
    """(lat, lon) bool: cell centres inside the region's countries."""
    def wanted(p):
        name, continent = p["ADMIN"], p["CONTINENT"]
        if region in ("India", "Russia"):
            return name == region
        if region == "Canada and Alaska":
            return name in ("Canada", "United States of America")
        if region == "Mexico and Central America":
            return continent == "North America" and name not in (
                "United States of America", "Canada", "Greenland")
        if region == "Australia and Oceania":
            return continent == "Oceania"
        if region == "Rest of Asia":
            return continent == "Asia" and name != "India"
        # French Guiana is part of France's outline; the box drops the rest.
        return p["CONTINENT"] == region or (region == "South America" and p["ADMIN"] == "France")

    lats, lons = gf.grid(region)
    points = np.array([(x, y) for y in lats for x in lons])
    inside = np.zeros(len(points), bool)
    for feature in countries["features"]:
        if not wanted(feature["properties"]):
            continue
        shape = feature["geometry"]
        polygons = shape["coordinates"] if shape["type"] == "MultiPolygon" else [shape["coordinates"]]
        for rings in polygons:
            hit = Path(rings[0]).contains_points(points)
            for hole in rings[1:]:
                hit &= ~Path(hole).contains_points(points)
            inside |= hit
    inside = inside.reshape(len(lats), len(lons))
    if region == "Canada and Alaska":  # the US model already covers the lower 48
        inside &= ~((lats < 50)[:, None] & (lons < -66)[None, :] & us_outline(countries, points,
                                                                           inside.shape))
    return inside


def us_outline(countries, points, shape):
    """(lat, lon) bool: cell centres inside the United States."""
    inside = np.zeros(len(points), bool)
    for feature in countries["features"]:
        if feature["properties"]["ADMIN"] == "United States of America":
            geometry = feature["geometry"]
            polygons = (geometry["coordinates"] if geometry["type"] == "MultiPolygon"
                        else [geometry["coordinates"]])
            for rings in polygons:
                inside |= Path(rings[0]).contains_points(points)
    return inside.reshape(shape)


def read_fires(work, regions):
    """{region: (days, lat, lon) bool} and the worldwide detections per day."""
    days = (END - FIRST).days + 1
    grids = {r: np.zeros((days, *[len(a) for a in gf.grid(r)]), bool) for r in regions}
    per_day = np.zeros(days, np.int64)
    for year in range(FIRST.year, END.year + 1):
        path = work / "fires.zip"
        with requests.get(ZIP.format(y=year), stream=True, timeout=600) as response:
            response.raise_for_status()
            with open(path, "wb") as out:
                for block in response.iter_content(1 << 20):
                    out.write(block)
        with zipfile.ZipFile(path) as archive:
            for member in archive.namelist():
                if not member.endswith(".csv"):
                    continue
                f = pd.read_csv(io.BytesIO(archive.read(member)), usecols=[
                    "latitude", "longitude", "acq_date", "acq_time", "confidence", "type"])
                f = f[(f.type == 0) & (f.confidence != "l")]
                utc = pd.to_datetime(f.acq_date) + pd.to_timedelta(f.acq_time // 100, unit="h")
                local = utc + pd.to_timedelta(f.longitude / 15, unit="h")  # solar time
                day = (local.dt.normalize() - pd.Timestamp(FIRST)).dt.days.to_numpy()
                lat, lon = f.latitude.to_numpy(), f.longitude.to_numpy()
                ok = (day >= 0) & (day < days)
                per_day += np.bincount(day[ok], minlength=days)
                for region, grid in grids.items():
                    south, north, west, east = BOXES[region]
                    here = ok & (lat >= south) & (lat < north) & (lon >= west) & (lon < east)
                    row = ((lat[here] - south) / gf.CELL).astype(int)
                    col = ((lon[here] - west) / gf.CELL).astype(int)
                    grid[day[here], row, col] = True
        path.unlink()
        print("fires", year, flush=True)
    return grids, per_day


def outages(per_day):
    """Days with far fewer detections worldwide than the weeks around them."""
    typical = pd.Series(per_day).rolling(61, center=True, min_periods=20).median()
    bad = per_day < 0.3 * typical.to_numpy()
    print("outage days:", [str(FIRST + dt.timedelta(days=int(i))) for i in np.flatnonzero(bad)])
    return bad


def train(region, fires, bad, mask, stores):
    lats, lons = gf.grid(region)
    row, col = np.nonzero(mask)
    cell_lat, cell_lon = lats[row].astype(np.float32), lons[col].astype(np.float32)
    fires = fires[:, row, col]
    wrow, wcol = gf.weather_index(cell_lat, cell_lon)

    starts = [i for i in range(0, len(fires) - gf.AHEAD, 7) if not bad[i + 1:i + 1 + gf.AHEAD].any()]
    dates = {i: FIRST + dt.timedelta(days=i) for i in starts}
    target = {i: fires[i + 1:i + 1 + gf.AHEAD].any(axis=0) for i in starts}
    year = {i: (dates[i] + dt.timedelta(days=4)).year for i in starts}

    def usual(skip=None):
        use = [i for i in starts if year[i] in USUAL_YEARS and year[i] != skip]
        return np.stack([np.mean([target[i] for i in use if gf.mid_month(dates[i]) == m], axis=0)
                         for m in range(12)]).astype(np.float32)

    usual_all = usual()
    usual_without = {y: usual(y) for y in USUAL_YEARS}

    splits = {"train": ("merra2", USUAL_YEARS), "validate": ("merra2", (2023,)),
              "test": ("geosit", TEST_YEARS)}
    data, test_weeks = {}, []
    rng = np.random.default_rng(0)
    for split, (product, years) in splits.items():
        chosen = [i for i in starts if year[i] in years
                  and dates[i] - dt.timedelta(days=gf.HISTORY - 1) >= FIRST]
        first = dates[chosen[0]] - dt.timedelta(days=gf.HISTORY - 1)
        weather = {n: gf.series(stores[product], n, wrow, wcol, first, dates[chosen[-1]])
                   for n in gf.VARIABLES}
        limit = TRAIN_ROWS if split != "test" else TEST_ROWS
        keep = min(1.0, limit / (len(chosen) * len(row)))
        xs, ys, when = [], [], []
        for i in chosen:
            k = (dates[i] - first).days
            window = {n: v[k - gf.HISTORY + 1:k + 1] for n, v in weather.items()}
            rate = usual_without.get(year[i], usual_all)[gf.mid_month(dates[i])]
            x = gf.features(window, dates[i], cell_lat, cell_lon, rate)
            ok = np.isfinite(x).all(axis=1)
            if not ok.any():
                continue
            if split == "test":
                test_weeks.append((i, x, ok))
            take = ok & (rng.random(len(row)) < keep)
            xs.append(x[take])
            ys.append(target[i][take])
            when.append(np.full(int(take.sum()), year[i]))
        assert len(xs) >= 0.9 * len(chosen), f"{split}: weather for {len(xs)} of {len(chosen)} weeks"
        data[split] = [np.concatenate(v) for v in (xs, ys, when)]
        print(region, split, len(data[split][1]), round(float(data[split][1].mean()), 4), flush=True)

    model = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=600, max_leaf_nodes=63, min_samples_leaf=500,
        l2_regularization=1.0, early_stopping=True, n_iter_no_change=30, random_state=0)
    model.fit(*data["train"][:2], X_val=data["validate"][0], y_val=data["validate"][1])

    x, y, when = data["test"]
    said = model.predict_proba(x)[:, 1]
    base = x[:, gf.FEATURES.index("usual_rate")]

    def score(p, pick):
        return {"average_precision": round(float(average_precision_score(y[pick], p[pick])), 4),
                "roc_auc": round(float(roc_auc_score(y[pick], p[pick])), 4),
                "brier": round(float(brier_score_loss(y[pick], p[pick])), 4)}

    by_year = {str(t): {"model": score(said, when == t), "usual_rate": score(base, when == t)}
               for t in TEST_YEARS}
    passed = all(s["model"]["average_precision"] > s["usual_rate"]["average_precision"]
                 and s["model"]["brier"] < s["usual_rate"]["brier"] for s in by_year.values())
    every = np.ones(len(y), bool)
    metrics = {"passed": passed, "model": score(said, every), "usual_rate": score(base, every),
               "by_year": by_year, "share_of_test_cell_weeks_with_fire": round(float(y.mean()), 4),
               "colour_top": float(np.clip(np.ceil(np.quantile(said, 0.99) * 10) / 10, 0.2, 1.0)),
               "trees": int(model.n_iter_)}
    print(region, json.dumps(metrics), flush=True)
    if not passed:
        return metrics

    onnx = to_onnx(model, x[:1], options={"zipmap": False}).SerializeToString()
    session = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])
    exported = session.run(None, {session.get_inputs()[0].name: x[:20000]})[1][:, 1]
    assert np.abs(exported - said[:20000]).max() < 1e-3, "ONNX differs from the trained model"

    slug = region.lower().replace(" ", "_")
    (ROOT / "model" / f"fire_{slug}.onnx").write_bytes(onnx)
    full_usual = np.zeros((12, *mask.shape), np.float16)
    full_usual[:, row, col] = usual_all
    np.savez_compressed(ROOT / "model" / f"fire_{slug}_usual.npz", usual=full_usual, mask=mask)
    predicted, observed, days = [], [], []
    for i, x_week, ok in test_weeks:
        p = np.full(mask.shape, 255, np.uint8)  # 255: no prediction
        p[row[ok], col[ok]] = np.rint(model.predict_proba(x_week[ok])[:, 1] * 200)
        seen = np.zeros(mask.shape, bool)
        seen[row, col] = target[i]
        predicted.append(p)
        observed.append(seen)
        days.append(dates[i].isoformat())
    np.savez_compressed(ROOT / "wildfire_data" / f"{slug}.npz", predicted=np.stack(predicted),
                        observed=np.stack(observed), dates=days)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=pathlib.Path, required=True)
    work = parser.parse_args().work
    work.mkdir(parents=True, exist_ok=True)
    countries = requests.get(COUNTRIES, timeout=120).json()
    # Regions already scored keep their result. Rerunning a failed one until it
    # passes would make the test years meaningless.
    path = ROOT / "model" / "fire_global_metrics.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    todo = [r for r in BOXES if r not in results]
    fires, per_day = read_fires(work, todo)
    bad = outages(per_day)
    stores = {p: gf.Store(p, "temporal") for p in ("merra2", "geosit")}
    for region in todo:
        results[region] = train(region, fires.pop(region), bad, land_mask(region, countries), stores)
        path.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
