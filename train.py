"""Compare frozen pretrained backbones with a linear head, export the best to ONNX.

Runs in GitHub Actions (see .github/workflows/train.yml).
"""
import collections
import hashlib
import json
import pathlib
import shutil

import kagglehub
import numpy as np
import onnxruntime as ort
import timm
import torch
from huggingface_hub import hf_hub_download, list_repo_files
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from preprocess import CLASSES, preprocess

SEED = 42
CANDIDATES = {
    "vit_small_patch16_dinov3.lvd1689m": {"img_size": 224},
    "vit_small_patch14_dinov2.lvd142m": {"img_size": 224},
    "mobilenetv4_conv_medium.e500_r256_in1k": {},
}
OUT = pathlib.Path("model")


class Classifier(torch.nn.Module):
    """Normalisation, backbone and linear head in one graph."""

    def __init__(self, backbone, head):
        super().__init__()
        cfg = backbone.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1))
        self.backbone = backbone
        self.head = torch.nn.Linear(head.coef_.shape[1], len(CLASSES))
        self.head.weight.data = torch.tensor(head.coef_, dtype=torch.float32)
        self.head.bias.data = torch.tensor(head.intercept_, dtype=torch.float32)

    def features(self, x):
        return self.backbone((x - self.mean) / self.std)

    def forward(self, x):
        return self.head(self.features(x)).softmax(dim=1)


def load_data():
    root = pathlib.Path(
        kagglehub.dataset_download("mahmoudreda55/satellite-image-classification")
    ) / "data"
    sizes = collections.Counter()
    seen, x, y = set(), [], []
    for label, name in enumerate(CLASSES):
        for path in sorted((root / name).iterdir()):
            with Image.open(path) as img:
                sizes[f"{name} {img.width}x{img.height}"] += 1
                arr = preprocess(img)
            digest = hashlib.sha256(arr.tobytes()).digest()
            if digest in seen:  # keep duplicates from crossing the split
                continue
            seen.add(digest)
            x.append(arr)
            y.append(label)
    print("image sizes by class:", dict(sizes))
    return np.stack(x), np.array(y), dict(sizes)


@torch.inference_mode()
def extract(backbone, x):
    cfg = backbone.pretrained_cfg
    mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
    return torch.cat(
        [backbone((torch.from_numpy(b) - mean) / std) for b in np.array_split(x, len(x) // 32)]
    ).numpy()


def main():
    torch.manual_seed(SEED)
    x, y, sizes = load_data()
    train, rest = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=SEED)

    results, fitted = {}, {}
    for name, kwargs in CANDIDATES.items():
        backbone = timm.create_model(name, pretrained=True, num_classes=0, **kwargs).eval()
        feats = extract(backbone, x)
        head = LogisticRegression(max_iter=5000).fit(feats[train], y[train])
        results[name] = head.score(feats[val], y[val])
        fitted[name] = (backbone, head, feats)
        print(f"{name}: val accuracy {results[name]:.4f}")

    best = max(results, key=results.get)  # chosen on validation, test is untouched
    backbone, head, feats = fitted[best]
    pred = head.predict(feats[test])

    OUT.mkdir(exist_ok=True)
    path = OUT / "classifier.onnx"
    model = Classifier(backbone, head).eval()
    torch.onnx.export(
        model, torch.from_numpy(x[:1]), path,
        input_names=["image"], output_names=["probs"],
        dynamic_axes={"image": {0: "n"}, "probs": {0: "n"}},
        opset_version=17, dynamo=False,
    )
    size_mb = path.stat().st_size / 1e6
    assert size_mb < 100, f"{size_mb:.0f} MB is over GitHub's file limit"

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    onnx_pred = np.concatenate(
        [session.run(None, {"image": x[b]})[0] for b in np.array_split(test, len(test) // 32)]
    ).argmax(1)
    agreement = float((onnx_pred == pred).mean())
    assert agreement > 0.998, f"ONNX disagrees with the trained model: {agreement}"

    # Ship the licence that comes with the chosen weights.
    repo = f"timm/{best}"
    licences = [f for f in list_repo_files(repo) if f.upper().startswith(("LICENSE", "NOTICE"))]
    for f in licences:
        shutil.copy(hf_hub_download(repo, f), OUT / f)
    if "dinov3" in best:
        assert licences, "DINOv3 weights must be redistributed with their licence"

    metrics = {
        "model": best,
        "val_accuracy_by_model": results,
        "test_accuracy": float((onnx_pred == y[test]).mean()),
        "test_report": classification_report(y[test], onnx_pred, target_names=CLASSES, output_dict=True),
        "test_confusion_matrix": confusion_matrix(y[test], onnx_pred).tolist(),
        "split": {"train": len(train), "val": len(val), "test": len(test)},
        "image_sizes_by_class": sizes,
        "onnx_size_mb": round(size_mb, 1),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    # One held-out image per class for the smoke test and the app's examples.
    examples = pathlib.Path("examples")
    examples.mkdir(exist_ok=True)
    for label, name in enumerate(CLASSES):
        i = next(i for i, p in zip(test, onnx_pred) if y[i] == label == p)
        Image.fromarray((x[i].transpose(1, 2, 0) * 255).round().astype(np.uint8)).save(examples / f"{name}.png")


if __name__ == "__main__":
    main()
