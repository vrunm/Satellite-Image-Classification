import json
import pathlib

from PIL import Image
from streamlit.testing.v1 import AppTest

from preprocess import CLASSES

config = json.loads(pathlib.Path("model/config.json").read_text())
app = AppTest.from_file("app.py", default_timeout=600).run()
assert not app.exception, app.exception
for name in CLASSES:
    Image.open(f"examples/{name}.jpg").verify()
    app.selectbox[0].select(name).run()
    assert not app.exception, app.exception
    assert app.subheader[0].value.startswith(name.replace("_", " ")), (name, app.subheader[0].value)
    print(name, "->", app.subheader[0].value)
print("ok")
