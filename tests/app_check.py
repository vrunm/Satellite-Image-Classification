"""Smoke test: major places load and can be picked, every example and the results page work."""
import pathlib

from streamlit.testing.v1 import AppTest

from satapp.landcover import places
from satapp.landcover.classes import LABELS

app = AppTest.from_file(str(pathlib.Path(__file__).resolve().parents[1] / "app.py"), default_timeout=600).run()
assert not app.exception, app.exception

found = places.load()  # live download, so a changed or missing file fails here
print({kind: len(names) for kind, names in found.items()})
for kind, name in [("Deserts", "Sahara"), ("Mountains", "Himalayas"), ("Rivers", "Nile"),
                   ("Lakes", "Lake Victoria"), ("Cities", "Tokyo")]:
    assert name in found[kind], (kind, name, list(found[kind])[:20])

how = next(r for r in app.radio if r.label == "Find a place by")
how.set_value("Browse major places").run()
assert not app.exception, app.exception
next(s for s in app.selectbox if s.label == "Type of place").select("Deserts").run()
next(s for s in app.selectbox if s.label.startswith("Place (")).select("Sahara").run()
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
app.sidebar.radio[0].set_value("Ocean currents").run()
assert not app.exception, app.exception
assert app.select_slider[0].options, "no GOFLOW frames"
app.select_slider[0].set_value(app.select_slider[0].options[-1]).run()
assert not app.exception, app.exception
app.sidebar.radio[0].set_value("Wildfire risk").run()
assert not app.exception, app.exception
assert len(app.metric) == 2 and len(app.dataframe) == 1
app.toggle[0].set_value(True).run()
assert not app.exception, app.exception
region = next(r for r in app.radio if r.label == "Region")
for name in region.options[1:]:
    next(r for r in app.radio if r.label == "Region").set_value(name).run()
    assert not app.exception, (name, app.exception)
    assert len(app.metric) == 2 and len(app.dataframe) == 1, name
    print("fire", name)
app.sidebar.radio[0].set_value("Live Earth").run()
assert not app.exception, app.exception
assert app.date_input, "no day picker"
print("ok")
