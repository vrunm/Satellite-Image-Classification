"""Baseline CNN, from 1-satellite-image-classification.ipynb."""
from tensorflow.keras.layers import AveragePooling2D, BatchNormalization, Conv2D, Dense, Dropout, Flatten, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from data import parse_args, report_examples

SIZE = (64, 64)


def build_model():
    return Sequential([
        Input(shape=(*SIZE, 3)),
        Conv2D(33, (3, 3), strides=2, activation="relu", padding="valid"),
        Conv2D(45, (3, 3), strides=2, activation="relu", padding="same"),
        BatchNormalization(),
        AveragePooling2D(2, 2),
        Flatten(),
        Dropout(0.1),
        Dense(84, activation="sigmoid"),
        Dense(60, activation="relu"),
        Dense(4, activation="softmax"),
    ])


def main():
    args = parse_args(default_epochs=5)
    generator = ImageDataGenerator(rescale=1.0 / 255, validation_split=0.2)
    train = generator.flow_from_directory(
        args.data_dir, target_size=SIZE, batch_size=32, class_mode="categorical", subset="training"
    )
    val = generator.flow_from_directory(
        args.data_dir, target_size=SIZE, batch_size=32, class_mode="categorical",
        shuffle=False, subset="validation",
    )
    model = build_model()
    model.summary()
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    model.fit(train, validation_data=val, epochs=args.epochs)
    report_examples(model, args.data_dir, SIZE, train.class_indices)
    if args.out:
        model.save(args.out)


if __name__ == "__main__":
    main()
