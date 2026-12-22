"""Offline smoke test: the map page renders, every example and the results page work."""
import pathlib

from streamlit.testing.v1 import AppTest

from landcover import LABELS

app = AppTest.from_file("app.py", default_timeout=600).run()
assert not app.exception, app.exception

menu = app.sidebar.radio[0]
menu.set_value("Upload an image").run()
examples = sorted(pathlib.Path("examples").glob("*.jpg"))
assert examples, "no examples"
for path in examples:
    app.selectbox[0].select(path.stem).run()
    assert not app.exception, app.exception
    assert app.subheader[0].value.startswith(LABELS[path.stem]), (path.stem, app.subheader[0].value)
    print(path.stem, "->", app.subheader[0].value)

app.sidebar.radio[0].set_value("Model results").run()
assert not app.exception, app.exception
assert len(app.metric) == 2 and len(app.dataframe) == 3
print("ok")
