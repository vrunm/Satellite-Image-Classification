import datetime as dt

import numpy as np

from satapp.wildfire import worldwide as gf


def test_grid_is_south_first_and_maps_to_the_nearest_weather_cell():
    lats, lons = gf.grid("India")
    assert lats[0] == 6.125 and lats[0] < lats[-1] and lons[0] == 68.125
    row, col = gf.weather_index([-90, 23.1], [-180, 78.0])
    assert row.tolist() == [0, 226] and col.tolist() == [0, 413]


def test_features_sum_and_average_the_right_days():
    weather = {n: np.zeros((gf.HISTORY, 2), np.float32) for n in gf.VARIABLES}
    weather["PRECTOTCORR"][:] = 1
    weather["T2M_MAX"][-7:] = 30
    cells = np.array([1.0, 2.0], np.float32)
    x = gf.features(weather, dt.date(2025, 3, 1), cells, cells, cells)
    first = dict(zip(gf.FEATURES, x[0]))
    assert x.shape == (2, len(gf.FEATURES))
    assert (first["rain7"], first["rain30"], first["tmax7"], first["usual_rate"]) == (7, 30, 30, 1)
