import base64
import io

import numpy as np
from PIL import Image

from satapp import globe as globe_page


def test_image_layer_is_north_row_first_and_stays_on_the_globe():
    grid = np.array([[np.nan, np.nan], [1.0, 1.0]])  # south row first
    layer = globe_page.image_layer(grid, [[-10, -180.25], [10, 179.75]], 1.0, ["#000000", "#ff0000"])
    assert (layer["west"], layer["south"], layer["east"], layer["north"]) == (-180, -10, 179.75, 10)
    pixels = np.array(Image.open(io.BytesIO(base64.b64decode(layer["url"].split(",")[1]))))
    assert pixels[0, 0].tolist() == [255, 0, 0, 217] and pixels[1, 0, 3] == 0


def test_page_has_no_placeholders_left():
    page = globe_page.globe_html("2026-12-22", ["2026-12-22"], [], [], [[0, 0, 0.1, 0.2]])
    assert "__" not in page.replace("__proto__", "")
    assert '"date": "2026-12-22"' in page


def test_page_has_street_map_and_street_view_link():
    page = globe_page.globe_html("2026-12-22", ["2026-12-22"], [], [], [])
    assert "https://tile.openstreetmap.org/{z}/{x}/{y}.png" in page
    assert "https://www.google.com/maps/@?api=1&map_action=pano&viewpoint=" in page
