"""Print the share of days with data, by year, at one cell of each POWER store."""
import datetime as dt
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import global_fire as gf  # noqa: E402

row, col = gf.weather_index([23.0], [78.0])
for product in ("geosit", "merra2"):
    store = gf.Store(product, "temporal")
    for name in gf.VARIABLES:
        t, y, x = store.meta[f"{name}/.zarray"]["chunks"]
        print(product, name, "chunks", (t, y, x), "base", store.base)
        v = gf.series(store, name, row, col, dt.date(2020, 1, 1), dt.date(2026, 12, 20))[:, 0]
        days = np.array([(dt.date(2020, 1, 1) + dt.timedelta(days=i)).year for i in range(len(v))])
        print("  temporal", {int(k): round(float(np.isfinite(v[days == k]).mean()), 2) for k in np.unique(days)})
spatial = gf.Store("geosit", "spatial")
for day in ("2020-06-01", "2022-06-01", "2023-03-01", "2023-09-01", "2024-06-01", "2025-06-01", "2026-12-01"):
    t = (dt.date.fromisoformat(day) - spatial.base).days
    block = spatial.chunk("T2M_MAX", f"{t}.0.0")
    print("spatial", day, None if block is None else round(float(block[0, row[0], col[0]]), 1))
