"""Copy one correctly classified EuroSAT test tile per class into an examples folder.

The files are copied unchanged: re-saving a JPEG can change the prediction.
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torchvision
from huggingface_hub import hf_hub_download
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def make_examples(model_path, out):
    from satapp.landcover.classes import CLASSES, to_array

    data = torchvision.datasets.EuroSAT(root=str(ROOT / "data"), download=True)
    files = {Path(path).stem: (path, label) for path, label in data.samples}
    listing = hf_hub_download("torchgeo/eurosat", "eurosat-spatial-test.txt", repo_type="dataset")
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    missing = set(range(len(CLASSES)))
    out.mkdir(parents=True, exist_ok=True)
    for line in open(listing):
        if not line.strip():
            continue
        path, label = files[Path(line.strip()).stem]
        if label not in missing:
            continue
        probs = session.run(None, {"image": to_array(Image.open(path))[None]})[0][0]
        if int(np.argmax(probs)) == label:
            shutil.copy(path, out / f"{CLASSES[label]}.jpg")
            missing.remove(label)
    assert not missing, f"no correct example for {[CLASSES[i] for i in missing]}"


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(ROOT))
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=ROOT / "model" / "landcover.onnx")
    parser.add_argument("--out", type=Path, default=ROOT / "examples")
    args = parser.parse_args()
    make_examples(args.model, args.out)
