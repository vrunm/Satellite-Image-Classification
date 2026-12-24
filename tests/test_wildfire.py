import datetime as dt

import numpy as np

from satapp.wildfire import us as wf


def test_features_use_the_last_days_and_the_target_month():
    weather = {n: np.zeros((wf.HISTORY, wf.ROWS, wf.COLS), np.float32) for n in wf.VARIABLES}
    weather["pr"][:] = 1
    weather["vpd"][-7:] = 2
    usual = np.arange(12, dtype=np.float32)[:, None, None] * np.ones((12, wf.ROWS, wf.COLS))
    x = wf.features(weather, dt.date(2024, 7, 30), usual)
    first = dict(zip(wf.FEATURES, x[0]))
    assert x.shape == (wf.ROWS * wf.COLS, len(wf.FEATURES))
    assert (first["pr7"], first["pr30"], first["vpd7"]) == (7, 30, 2)
    assert first["usual_rate"] == 7  # the middle of the predicted week is in August
    assert np.isclose(first["lat"], 49.4) and np.isclose(first["lon"], -124.7666666)


def test_packed_values_are_scaled_and_missing_becomes_nan():
    out = wf.decode("tmmx", np.array([800, wf.MISSING], np.uint16))
    assert out[0] == 300 and np.isnan(out[1])
