"""Train a frozen MobileNetV2 with a new 4-class head, evaluate it once, export ONNX."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import kagglehub
import numpy as np
import onnxruntime as ort
import torch
import torchvision
from huggingface_hub import hf_hub_download
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from landcover import CLASSES, to_array  # noqa: E402

SEED = 42


def load_dataset():
    """Return paths, images and labels with exact duplicates removed."""
    data = Path(kagglehub.dataset_download("mahmoudreda55/satellite-image-classification")) / "data"
    paths, images, labels, seen = [], [], [], set()
    for label, name in enumerate(CLASSES):
        for path in sorted((data / name).iterdir()):
            array = to_array(Image.open(path))
            digest = hashlib.sha256(array.tobytes()).digest()
            if digest in seen:
                continue
            seen.add(digest)
            paths.append(path)
            images.append(array)
            labels.append(label)
    return paths, np.stack(images), np.array(labels)


class LandCover(nn.Module):
    """uint8 (N, 64, 64, 3) in, class probabilities out."""

    def __init__(self):
        super().__init__()
        base = torchvision.models.mobilenet_v2(weights="IMAGENET1K_V2")
        self.features = base.features
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, len(CLASSES)))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def embed(self, x):
        x = x.permute(0, 3, 1, 2).float() / 255
        x = nn.functional.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        return self.features((x - self.mean) / self.std).mean(dim=(2, 3))

    def forward(self, x):
        return self.head(self.embed(x)).softmax(dim=1)


@torch.no_grad()
def embed_all(model, images):
    return torch.cat([model.embed(torch.from_numpy(images[i:i + 64]))
                      for i in range(0, len(images), 64)])


def train_head(model, x_train, y_train, x_val, y_val, epochs=30):
    optimizer = torch.optim.Adam(model.head.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    best_loss, best_state = float("inf"), None
    for epoch in range(epochs):
        model.head.train()
        for batch in torch.randperm(len(x_train)).split(64):
            optimizer.zero_grad()
            loss_fn(model.head(x_train[batch]), y_train[batch]).backward()
            optimizer.step()
        model.head.eval()
        with torch.no_grad():
            val_loss = loss_fn(model.head(x_val), y_val).item()
        print(f"epoch {epoch + 1}: val_loss={val_loss:.4f}")
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.clone() for k, v in model.head.state_dict().items()}
    model.head.load_state_dict(best_state)


def clip_predict(paths):
    """The app's current zero-shot model, for comparison on the same test images."""
    config = json.loads((ROOT / "model" / "config.json").read_text())
    weights = hf_hub_download(config["repo"], config["file"], revision=config["revision"])
    session = ort.InferenceSession(weights, providers=["CPUExecutionProvider"])
    text = np.array(config["text_embeddings"], dtype=np.float32)
    text /= np.linalg.norm(text, axis=1, keepdims=True)
    mean = np.array(config["mean"], dtype=np.float32)
    std = np.array(config["std"], dtype=np.float32)
    predictions = []
    for path in paths:
        img = Image.open(path).convert("RGB").resize((224, 224), config["resample"])
        pixels = (np.asarray(img, dtype=np.float32) / 255 - mean) / std
        batch = pixels.transpose(2, 0, 1)[None]
        embedding = session.run(None, {session.get_inputs()[0].name: batch})[0][0]
        predictions.append(int((text @ embedding).argmax()))
    return np.array(predictions)


def scores(y_true, y_pred):
    labels = list(range(len(CLASSES)))
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "by_class": classification_report(y_true, y_pred, labels=labels, target_names=CLASSES,
                                          output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)

    paths, images, labels = load_dataset()
    train, rest = train_test_split(np.arange(len(labels)), test_size=0.3,
                                   stratify=labels, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=labels[rest], random_state=SEED)

    model = LandCover().eval()
    y = torch.from_numpy(labels)
    train_head(model, embed_all(model, images[train]), y[train],
               embed_all(model, images[val]), y[val])
    model.eval()

    onnx_path = out / "landcover.onnx"
    torch.onnx.export(model, (torch.from_numpy(images[:2]),), str(onnx_path),
                      input_names=["image"], output_names=["probabilities"],
                      dynamic_shapes=({0: torch.export.Dim("batch")},),
                      dynamo=True, external_data=False)

    # Test metrics come from the exported file, which is what would be served.
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    probabilities = np.concatenate([session.run(None, {"image": images[test[i:i + 64]]})[0]
                                    for i in range(0, len(test), 64)])
    with torch.no_grad():
        expected = torch.cat([model(torch.from_numpy(images[test[i:i + 64]]))
                              for i in range(0, len(test), 64)]).numpy()
    if not np.allclose(probabilities, expected, atol=1e-3):
        raise SystemExit("ONNX output differs from the PyTorch model")

    metrics = {
        "note": "Each class appears to come from a single source, so a high score "
                "does not show that the model recognises terrain in other imagery.",
        "seed": SEED,
        "classes": CLASSES,
        "images": {"train": len(train), "val": len(val), "test": len(test)},
        "torch": torch.__version__,
        "trained": scores(labels[test], probabilities.argmax(axis=1)),
        "zero_shot_clip": scores(labels[test], clip_predict([paths[i] for i in test])),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
