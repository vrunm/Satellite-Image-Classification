import onnxruntime as ort
from PIL import Image
from streamlit.testing.v1 import AppTest

from preprocess import CLASSES, predict

session = ort.InferenceSession("model/classifier.onnx", providers=["CPUExecutionProvider"])
for name in CLASSES:
    img = Image.open(f"examples/{name}.png")
    # A larger copy checks that upload resolution does not change the answer.
    for candidate in (img, img.resize((1024, 1024))):
        probs = predict(session, candidate)
        assert max(probs, key=probs.get) == name, (name, probs)

app = AppTest.from_file("app.py", default_timeout=60).run()
for name in CLASSES:
    app.selectbox[0].select(name).run()
    assert not app.exception, app.exception
    assert app.subheader[0].value.startswith(name.replace("_", " "))
print("ok")
