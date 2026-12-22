"""Dataset location and prediction helper shared by the training scripts."""
import argparse
import pathlib

import kagglehub
import numpy as np
from tensorflow.keras.preprocessing.image import img_to_array, load_img

DATASET = "mahmoudreda55/satellite-image-classification"


def parse_args(default_epochs):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", help="folder with one sub-folder per class; downloaded if omitted")
    parser.add_argument("--epochs", type=int, default=default_epochs)
    parser.add_argument("--out", help="where to save the trained model, e.g. model.keras")
    args = parser.parse_args()
    args.data_dir = args.data_dir or str(pathlib.Path(kagglehub.dataset_download(DATASET)) / "data")
    return args


def predict_class(model, path, size, class_indices):
    x = img_to_array(load_img(path, target_size=size))[None] / 255.0
    names = {index: name for name, index in class_indices.items()}
    return names[int(np.argmax(model.predict(x, verbose=0)))]


def report_examples(model, data_dir, size, class_indices):
    for name in class_indices:
        path = sorted(pathlib.Path(data_dir, name).iterdir())[0]
        print(f"{name}: predicted {predict_class(model, path, size, class_indices)} ({path.name})")
