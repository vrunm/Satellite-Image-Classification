import numpy as np

import currents


def test_regional_grid_is_south_first_and_blank_at_the_equator():
    rows = ["time (UTC),latitude (degrees_north),longitude (degrees_east),ugos (m s-1),vgos (m s-1)"]
    for lat in (10.125, 0.125):
        for lon in (50.125, 50.375):
            rows.append(f"2026-12-02T00:00:00Z,{lat},{lon},{lat},0.5")
    u, v, lats, lons, day = currents.parse_regional("\n".join(rows))
    assert lats.tolist() == [0.125, 10.125] and lons.tolist() == [50.125, 50.375]
    assert np.isnan(u[0]).all() and u[1].tolist() == [10.125, 10.125]
    assert day == "2026-12-02"
