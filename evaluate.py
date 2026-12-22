"""Pick a pretrained zero-shot model and measure it. Nothing is trained or fitted.

Model, ONNX variant and label wording are chosen on a validation sample, and
accuracy is reported on a separate test sample.
"""
import json
import pathlib
import random
import shutil

import kagglehub
import numpy as np
import onnxruntime as ort
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image
from transformers import AutoTokenizer

from preprocess import CLASSES, embed_image, scores

HALF = [0.5] * 3
MODELS = {
    "onnx-community/siglip2-base-patch16-224-ONNX": {
        "resample": Image.BILINEAR, "mean": HALF, "std": HALF, "length": 64,
    },
    "Xenova/siglip-base-patch16-224": {
        "resample": Image.BICUBIC, "mean": HALF, "std": HALF, "length": 64,
    },
    "Xenova/clip-vit-base-patch32": {
        "resample": Image.BICUBIC,
        "mean": [0.48145466, 0.4578275, 0.40821073],
        "std": [0.26862954, 0.26130258, 0.27577711],
        "length": 77,
    },
}
VARIANTS = ["onnx/vision_model.onnx", "onnx/vision_model_quantized.onnx"]
# One description per class, in the order of CLASSES.
PROMPTS = {
    "plain": ["clouds", "a desert", "a green area", "water"],
    "satellite": [f"a satellite image of {d}." for d in ["clouds", "a desert", "a forest", "water"]],
    "detailed": [
        "a satellite photo of white clouds.",
        "a satellite photo of a sandy desert.",
        "a satellite photo of green forest and vegetation.",
        "a satellite photo of a sea or lake.",
    ],
}
PER_CLASS_VAL, PER_CLASS_TEST = 100, 300


def session(path):
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def text_embeddings(repo, revision, length):
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
    text = session(hf_hub_download(repo, "onnx/text_model.onnx", revision=revision))
    names = [o.name for o in text.get_outputs()]
    output = "text_embeds" if "text_embeds" in names else "pooler_output"
    out = {}
    for key, prompts in PROMPTS.items():
        enc = tokenizer(prompts, padding="max_length", max_length=length, return_tensors="np")
        feed = {i.name: enc[i.name].astype(np.int64) for i in text.get_inputs()}
        emb = text.run([output], feed)[0]
        out[key] = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    return out


def embed_files(vision, files, config):
    out = []
    for path, _ in files:
        with Image.open(path) as img:
            out.append(embed_image(vision, img, config))
    return np.stack(out)


def main():
    root = pathlib.Path(
        kagglehub.dataset_download("mahmoudreda55/satellite-image-classification")
    ) / "data"
    rng = random.Random(42)
    val, test = [], []
    for label, name in enumerate(CLASSES):
        files = sorted((root / name).iterdir())
        rng.shuffle(files)
        val += [(f, label) for f in files[:PER_CLASS_VAL]]
        test += [(f, label) for f in files[PER_CLASS_VAL:PER_CLASS_VAL + PER_CLASS_TEST]]
    y_val = np.array([y for _, y in val])
    y_test = np.array([y for _, y in test])

    results, best = [], None
    for repo, settings in MODELS.items():
        revision = HfApi().model_info(repo).sha
        texts = text_embeddings(repo, revision, settings["length"])
        for variant in VARIANTS:
            config = {
                "repo": repo, "revision": revision, "file": variant,
                "resample": int(settings["resample"]),
                "mean": settings["mean"], "std": settings["std"],
            }
            vision = session(hf_hub_download(repo, variant, revision=revision))
            embs = embed_files(vision, val, config)
            for key, text_embs in texts.items():
                acc = float(((embs @ text_embs.T).argmax(1) == y_val).mean())
                results.append({"model": repo, "file": variant, "prompts": key, "val_accuracy": acc})
                print(f"{repo} {variant} {key}: val accuracy {acc:.4f}", flush=True)
                # Ties go to the smaller file (the quantized variant comes second).
                if best is None or acc > best[0] or (acc == best[0] and repo == best[1]["repo"]):
                    best = (acc, {**config, "prompts": key, "text_embeddings": text_embs.tolist()})

    config = best[1]
    vision = session(hf_hub_download(config["repo"], config["file"], revision=config["revision"]))
    text_embs = np.float32(config["text_embeddings"])
    test_embs = embed_files(vision, test, config)
    pred = np.array([scores(e, text_embs).argmax() for e in test_embs])
    confusion = [[int(((y_test == i) & (pred == j)).sum()) for j in range(4)] for i in range(4)]
    metrics = {
        "model": config["repo"], "file": config["file"], "prompts": PROMPTS[config["prompts"]],
        "test_images": len(test),
        "test_accuracy": float((pred == y_test).mean()),
        "test_recall_by_class": {n: confusion[i][i] / sum(confusion[i]) for i, n in enumerate(CLASSES)},
        "test_confusion_matrix": confusion,
        "validation": results,
    }
    out = pathlib.Path("model")
    out.mkdir(exist_ok=True)
    (out / "config.json").write_text(json.dumps(config))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "validation"}, indent=2))

    # One correctly classified test image per class, for the smoke test and the app.
    examples = pathlib.Path("examples")
    examples.mkdir(exist_ok=True)
    for label, name in enumerate(CLASSES):
        hits = [f for (f, y), p in zip(test, pred) if y == p == label]
        assert hits, f"the model never gets {name} right"
        shutil.copy(hits[0], examples / f"{name}.jpg")


if __name__ == "__main__":
    main()
