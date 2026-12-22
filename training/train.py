"""Fine-tune MobileNetV2 on EuroSAT RGB, evaluate it once, export ONNX.

Uses TorchGeo's spatial split (by longitude), so test tiles come from a
different part of Europe than training tiles.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torchvision
from huggingface_hub import hf_hub_download
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from landcover import CLASSES, to_array  # noqa: E402

SEED = 42


def load_splits():
    data = torchvision.datasets.EuroSAT(root=str(ROOT / "data"), download=True)
    files = {Path(path).stem: (path, label) for path, label in data.samples}
    names = [data.classes[i] for i in range(len(data.classes))]
    assert names == CLASSES, names
    splits = {}
    for split in ("train", "val", "test"):
        listing = hf_hub_download("torchgeo/eurosat", f"eurosat-spatial-{split}.txt",
                                  repo_type="dataset")
        stems = [Path(line.strip()).stem for line in open(listing) if line.strip()]
        chosen = [files[stem] for stem in stems]  # KeyError if names do not match
        splits[split] = (np.stack([to_array(Image.open(p)) for p, _ in chosen]),
                         np.array([label for _, label in chosen]))
    return splits


class LandCover(nn.Module):
    """uint8 (N, 64, 64, 3) in, class probabilities out."""

    def __init__(self):
        super().__init__()
        base = torchvision.models.mobilenet_v2(weights="IMAGENET1K_V2")
        self.features = base.features
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, len(CLASSES)))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def logits(self, x):  # x: float (N, 3, 64, 64) in 0-1
        x = nn.functional.interpolate(x, size=(128, 128), mode="bilinear", align_corners=False)
        return self.head(self.features((x - self.mean) / self.std).mean(dim=(2, 3)))

    def forward(self, x):
        return self.logits(x.permute(0, 3, 1, 2).float() / 255).softmax(dim=1)


def augment(x):
    """Flips, turns and colour changes, since live imagery is rendered differently."""
    n = len(x)
    if torch.rand(1) < 0.5:
        x = x.flip(3)
    x = x.rot90(int(torch.randint(4, (1,))), (2, 3))
    gain = (1 + 0.6 * (torch.rand(n, 1, 1, 1) - 0.5)) * (1 + 0.2 * (torch.rand(n, 3, 1, 1) - 0.5))
    x = x * gain
    contrast = 1 + 0.6 * (torch.rand(n, 1, 1, 1) - 0.5)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    return ((x - mean) * contrast + mean).clamp(0, 1)


def as_input(images):
    return torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255


@torch.no_grad()
def predict(model, images):
    return torch.cat([model(torch.from_numpy(images[i:i + 128]))
                      for i in range(0, len(images), 128)]).numpy()


def train(model, splits, epochs):
    images, labels = splits["train"]
    val_images, val_labels = splits["val"]
    y = torch.from_numpy(labels)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    steps = len(y) // 64
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 6e-4, total_steps=steps * epochs)
    best, best_state = 0.0, None
    for epoch in range(epochs):
        model.train()
        for batch in torch.randperm(len(y))[:steps * 64].split(64):
            optimizer.zero_grad()
            x = augment(as_input(images[batch.numpy()]))
            nn.functional.cross_entropy(model.logits(x), y[batch]).backward()
            optimizer.step()
            schedule.step()
        model.eval()
        accuracy = accuracy_score(val_labels, predict(model, val_images).argmax(1))
        print(f"epoch {epoch + 1}: val_accuracy={accuracy:.4f}", flush=True)
        if accuracy > best:
            best = accuracy
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    (args.out / "examples").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)

    splits = load_splits()
    model = LandCover()
    train(model, splits, args.epochs)

    images, labels = splits["test"]
    onnx_path = args.out / "landcover.onnx"
    torch.onnx.export(model, (torch.from_numpy(images[:2]),), str(onnx_path),
                      input_names=["image"], output_names=["probabilities"],
                      dynamic_shapes=({0: torch.export.Dim("batch")},),
                      dynamo=True, external_data=False)

    # Test metrics come from the exported file, which is what gets served.
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    probs = np.concatenate([session.run(None, {"image": images[i:i + 128]})[0]
                            for i in range(0, len(images), 128)])
    if not np.allclose(probs, predict(model, images), atol=1e-3):
        raise SystemExit("ONNX output differs from the PyTorch model")
    pred = probs.argmax(1)

    ids = list(range(len(CLASSES)))
    metrics = {
        "split": "TorchGeo EuroSAT spatial split",
        "images": {name: len(split[1]) for name, split in splits.items()},
        "accuracy": accuracy_score(labels, pred),
        "by_class": classification_report(labels, pred, labels=ids, target_names=CLASSES,
                                          output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(labels, pred, labels=ids).tolist(),
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    for i, name in enumerate(CLASSES):
        hits = np.flatnonzero((labels == i) & (pred == i))
        if len(hits):
            Image.fromarray(images[hits[0]]).save(args.out / "examples" / f"{name}.jpg", quality=95)


if __name__ == "__main__":
    main()
