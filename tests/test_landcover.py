import numpy as np
import pytest
from PIL import Image

from satapp.landcover.classes import to_array
from satapp.landcover.satellite import normalise_longitude


@pytest.mark.parametrize("mode", ["RGB", "CMYK", "RGBA", "L"])
@pytest.mark.parametrize("size", [(64, 64), (256, 256)])
def test_every_input_has_the_same_shape(mode, size):
    array = to_array(Image.new(mode, size))
    assert array.shape == (64, 64, 3)
    assert array.dtype == np.uint8


def test_channels_stay_in_rgb_order():
    assert to_array(Image.new("RGB", (64, 64), (255, 0, 0)))[0, 0].tolist() == [255, 0, 0]


@pytest.mark.parametrize("lon, expected", [(10, 10), (190, -170), (-190, 170), (370, 10)])
def test_longitude_wraps(lon, expected):
    assert normalise_longitude(lon) == expected
