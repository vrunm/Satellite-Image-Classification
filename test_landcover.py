import numpy as np
import pytest
from PIL import Image

from landcover import to_array


@pytest.mark.parametrize("mode", ["RGB", "CMYK", "RGBA", "L"])
@pytest.mark.parametrize("size", [(64, 64), (256, 256)])
def test_every_input_has_the_same_shape(mode, size):
    array = to_array(Image.new(mode, size))
    assert array.shape == (64, 64, 3)
    assert array.dtype == np.uint8


def test_channels_stay_in_rgb_order():
    assert to_array(Image.new("RGB", (64, 64), (255, 0, 0)))[0, 0].tolist() == [255, 0, 0]
