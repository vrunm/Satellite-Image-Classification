import numpy as np

from satapp.ocean.page import colourise


def test_colours_survive_as_given():
    out = colourise(np.array([[1.0, np.nan]]), 0, 1, ["#1d4ed8", "#1d4ed8"])
    assert out.dtype == np.uint8
    assert out[0, 0].tolist() == [29, 78, 216, 217] and out[0, 1, 3] == 0
