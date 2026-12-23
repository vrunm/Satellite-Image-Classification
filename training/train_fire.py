"""Train the wildfire model: will satellites see a fire in this cell in the next 7 days?

Labels: NASA FIRMS VIIRS (S-NPP) vegetation fire detections. Weather: gridMET.
Split by year: train 2012-2021, validate 2022, test 2023-2025.
Needs requirements-train-fire.txt. Downloads about 4 GB into the cache folder.

    python training/train_fire.py --cache /path/to/cache
"""
import argparse
import datetime as dt
import json
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnxruntime as ort
import pandas as pd
import requests
from skl2onnx import to_onnx
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import wildfire as wf  # noqa: E402

FIRMS = ("https://firms.modaps.eosdis.nasa.gov/data/country/viirs-snpp/"
         "{y}/viirs-snpp_{y}_United_States.csv")
TRAIN, VALIDATE, TEST = range(2012, 2022), range(2022, 2023), range(2023, 2026)
YEARS = range(2012, 2026)
KEEP = 0.35  # random share of training rows, to fit in memory


def download(url, path):
    if not path.exists():
        response = requests.get(url, timeout=600)
        response.raise_for_status()
        path.write_bytes(response.content)


def year_weather(cache, name, year):
    path = cache / f"{name}_{year}.npy"
    if not path.exists():
        last = min(wf.day_index(dt.date(year, 12, 31)), wf.latest_day())
        for attempt in range(4):
            try:
                raw = wf.fetch_raw(name, wf.day_index(dt.date(year, 1, 1)), last)
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
        np.save(path, raw)
        print("got", path.name, flush=True)
    return path


def fire_days(cache):
    """(days, ROWS, COLS) bool: a vegetation fire was detected, by local date."""
    first = wf.day_index(dt.date(YEARS[0], 1, 1))
    days = wf.day_index(dt.date(YEARS[-1], 12, 31)) - first + 1
    grid = np.zeros((days, wf.ROWS, wf.COLS), bool)
    for year in YEARS:
        path = cache / f"fire_{year}.csv"
        download(FIRMS.format(y=year), path)
        f = pd.read_csv(path, usecols=["latitude", "longitude", "acq_date", "acq_time",
                                       "confidence", "type"])
        f = f[(f.type == 0) & (f.confidence != "l")]
        utc = pd.to_datetime(f.acq_date) + pd.to_timedelta(f.acq_time // 100, unit="h")
        local = utc + pd.to_timedelta(f.longitude / 15, unit="h")  # solar time
        day = (local.dt.normalize() - pd.Timestamp(wf.EPOCH)).dt.days.to_numpy() - first
        row = np.rint((wf.NORTH - f.latitude.to_numpy()) / wf.STEP).astype(int)
        col = np.rint((f.longitude.to_numpy() - wf.WEST) / wf.STEP).astype(int)
        ok = (day >= 0) & (day < days) & (row >= 0) & (row < wf.ROWS) & (col >= 0) & (col < wf.COLS)
        grid[day[ok], row[ok], col[ok]] = True
        print(year, int(ok.sum()), "detections", flush=True)
    return grid, first


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=pathlib.Path, required=True)
    cache = parser.parse_args().cache
    cache.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda job: year_weather(cache, *job),
                      [(n, y) for y in YEARS for n in wf.VARIABLES]))
    fires, first = fire_days(cache)
    packed = {n: np.concatenate([np.load(year_weather(cache, n, y), mmap_mode="r")
                                 for y in YEARS]) for n in wf.VARIABLES}

    # Every seventh day, so predicted weeks do not overlap.
    starts = np.arange(wf.HISTORY - 1, len(fires) - wf.AHEAD, 7)
    dates = [wf.index_date(first + i) for i in starts]
    target = np.stack([fires[i + 1:i + 1 + wf.AHEAD].any(axis=0) for i in starts])
    years = np.array([(d + dt.timedelta(days=4)).year for d in dates])
    months = np.array([wf.mid_month(d) for d in dates])

    def usual_rate(skip_year=None):
        """Share of training weeks with fire, leaving out the year being predicted."""
        use = np.isin(years, TRAIN) & (years != skip_year)
        return np.stack([target[use & (months == m)].mean(axis=0) for m in range(12)])

    rate_all = usual_rate()
    rates = {y: usual_rate(y) for y in TRAIN}

    def window(i):
        return {n: wf.decode(n, packed[n][i - wf.HISTORY + 1:i + 1]) for n in wf.VARIABLES}

    mask = wf.land(window(starts[0])).ravel()
    rng = np.random.default_rng(0)
    parts = {"train": [], "validate": [], "test": []}
    for k, i in enumerate(starts):
        year = years[k]
        split = ("train" if year in TRAIN else "validate" if year in VALIDATE
                 else "test" if year in TEST else None)
        if split is None:
            continue
        weather = window(i)
        x = wf.features(weather, dates[k], rates.get(year, rate_all))[mask]
        y = target[k].ravel()[mask]
        ok = np.isfinite(x).all(axis=1)
        if split == "train":
            ok &= rng.random(len(y)) < KEEP
        parts[split].append((x[ok], y[ok], k, ok))
    data = {s: (np.concatenate([p[0] for p in parts[s]]),
                np.concatenate([p[1] for p in parts[s]])) for s in parts}
    print({s: (len(v[1]), round(float(v[1].mean()), 4)) for s, v in data.items()}, flush=True)

    model = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=600, max_leaf_nodes=63, min_samples_leaf=500,
        l2_regularization=1.0, early_stopping=True, n_iter_no_change=30, random_state=0)
    model.fit(*data["train"], X_val=data["validate"][0], y_val=data["validate"][1])

    x, y = data["test"]
    predicted = model.predict_proba(x)[:, 1]
    usual = x[:, wf.FEATURES.index("usual_rate")]

    def score(p, probability=True):
        out = {"average_precision": round(float(average_precision_score(y, p)), 4),
               "roc_auc": round(float(roc_auc_score(y, p)), 4)}
        if probability:
            out["brier"] = round(float(brier_score_loss(y, p)), 4)
        return out

    bins = np.minimum((predicted * 10).astype(int), 9)
    metrics = {
        "train_years": [TRAIN[0], TRAIN[-1]], "validation_years": [VALIDATE[0], VALIDATE[-1]],
        "test_years": [TEST[0], TEST[-1]], "test_rows": len(y),
        "share_of_test_cell_weeks_with_fire": round(float(y.mean()), 4),
        "model": score(predicted), "usual_rate_baseline": score(usual),
        "erc_baseline": score(x[:, wf.FEATURES.index("erc7")], probability=False),
        "calibration": [{"predicted": round(float(predicted[bins == b].mean()), 3),
                         "observed": round(float(y[bins == b].mean()), 3),
                         "rows": int((bins == b).sum())} for b in range(10) if (bins == b).any()],
        "trees": int(model.n_iter_),
    }
    print(json.dumps(metrics, indent=1))

    onnx = to_onnx(model, data["train"][0][:1], options={"zipmap": False})
    blob = onnx.SerializeToString()
    session = ort.InferenceSession(blob, providers=["CPUExecutionProvider"])
    exported = session.run(None, {session.get_inputs()[0].name: x[:20000]})[1][:, 1]
    gap = float(np.abs(exported - predicted[:20000]).max())
    assert gap < 1e-3, f"ONNX differs from the trained model by {gap}"
    (ROOT / "model" / "wildfire.onnx").write_bytes(blob)
    (ROOT / "model" / "wildfire_metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    np.savez_compressed(ROOT / "model" / "wildfire_usual_rate.npz",
                        rate=rate_all.astype(np.float16))

    # Test weeks for the app: what the model said and what satellites then saw.
    said, saw, days = [], [], []
    for x_week, _, k, ok in parts["test"]:
        full = np.full(wf.ROWS * wf.COLS, 255, np.uint8)  # 255: outside the US
        full[np.flatnonzero(mask)[ok]] = np.rint(model.predict_proba(x_week)[:, 1] * 200)
        said.append(full.reshape(wf.ROWS, wf.COLS))
        saw.append(target[k])
        days.append(dates[k].isoformat())
    (ROOT / "wildfire_data").mkdir(exist_ok=True)
    np.savez_compressed(ROOT / "wildfire_data" / "test_weeks.npz", predicted=np.stack(said),
                        observed=np.stack(saw), dates=days)


if __name__ == "__main__":
    main()
