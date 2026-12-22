"""MobileNetV2 transfer learning, from 2.satellite-image-classification-mobile-netv2.ipynb.

As in the notebook, the ImageNet base is frozen and there is no validation split,
so the accuracy printed during training is training accuracy.
"""
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from data import parse_args, report_examples

SIZE = (224, 224)


def build_model():
    base = MobileNetV2(input_shape=(*SIZE, 3), weights="imagenet", include_top=False)
    base.trainable = False
    return Sequential([
        base,
        Dense(100, activation="relu"),
        GlobalAveragePooling2D(),
        Dense(4, activation="softmax"),
    ])


def main():
    args = parse_args(default_epochs=30)
    train = ImageDataGenerator(rescale=1.0 / 255).flow_from_directory(
        args.data_dir, target_size=SIZE, batch_size=32, class_mode="categorical"
    )
    model = build_model()
    model.summary()
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    model.fit(train, epochs=args.epochs)
    report_examples(model, args.data_dir, SIZE, train.class_indices)
    if args.out:
        model.save(args.out)


if __name__ == "__main__":
    main()
