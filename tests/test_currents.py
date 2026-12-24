import io

import numpy as np
import pytest
import requests

from satapp.ocean import currents


def test_regional_grid_is_south_first_and_blank_at_the_equator():
    rows = ["time (UTC),latitude (degrees_north),longitude (degrees_east),ugos (m s-1),vgos (m s-1)"]
    for lat in (10.125, 0.125):
        for lon in (50.125, 50.375):
            rows.append(f"2026-12-02T00:00:00Z,{lat},{lon},{lat},0.5")
    u, v, lats, lons, day = currents.parse_regional("\n".join(rows))
    assert lats.tolist() == [0.125, 10.125] and lons.tolist() == [50.125, 50.375]
    assert np.isnan(u[0]).all() and u[1].tolist() == [10.125, 10.125]
    assert day == "2026-12-02"


class Reply:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass


def test_saved_copy_is_used_only_when_noaa_fails(monkeypatch):
    stored = io.BytesIO()
    np.savez_compressed(stored, grid=[[1.5]], bounds=[[-60.5, 0], [60.5, 360]], date="2026-12-01")

    def get(url, **_):
        if url == currents.SAVED_URL + "sst_anomaly.npz":
            return Reply(stored.getvalue())
        raise requests.ConnectionError(url)

    monkeypatch.setattr(currents.requests, "get", get)
    grid, bounds, day, saved = currents.latest_sst_anomaly()
    assert grid.tolist() == [[1.5]] and bounds == [[-60.5, 0], [60.5, 360]]
    assert day == "2026-12-01" and saved is True


def test_no_saved_copy_reports_the_noaa_error(monkeypatch):
    def get(url, **_):
        raise requests.ConnectionError(url)

    monkeypatch.setattr(currents.requests, "get", get)
    with pytest.raises(requests.ConnectionError, match="coastwatch"):
        currents.latest_regional("India")
