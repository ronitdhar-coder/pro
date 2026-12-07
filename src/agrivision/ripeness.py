"""Tomato ripeness classifier placeholder."""


def predict_ripeness(_image):
    """Return unripe, ripe, or overripe."""
    raise NotImplementedError("Tomato ripeness grading is not implemented yet.")
from pathlib import Path
import json
import cv2
import numpy as np

from .tensorflow_runtime import load_tensorflow


def build_ripeness_model(class_count: int = 3):
    try:
        tf = load_tensorflow()
    except ImportError as exc:
        raise RuntimeError("TensorFlow is required to build the ripeness model") from exc

    base = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3),
    )
    base.trainable = False
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(class_count, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_ripeness_model(
    train_dir: str | Path,
    validation_dir: str | Path,
    model_dir: str | Path = "models",
    epochs: int = 10,
) -> dict:
    try:
        tf = load_tensorflow()
    except ImportError as exc:
        raise RuntimeError("TensorFlow is required to train ripeness models") from exc

    train = tf.keras.utils.image_dataset_from_directory(
        train_dir, image_size=(224, 224), batch_size=32
    )
    validation = tf.keras.utils.image_dataset_from_directory(
        validation_dir, image_size=(224, 224), batch_size=32
    )
    class_names = train.class_names
    train = train.map(lambda image, label: (image / 255.0, label))
    validation = validation.map(lambda image, label: (image / 255.0, label))
    model = build_ripeness_model(len(class_names))
    history = model.fit(train, validation_data=validation, epochs=epochs)
    output = Path(model_dir)
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "ripeness_model.keras"
    model.save(model_path)
    (output / "ripeness_classes.json").write_text(
        json.dumps(class_names), encoding="utf-8"
    )
    return {
        "model_path": str(model_path),
        "class_names": class_names,
        "history": history.history,
    }


def predict_ripeness(
    image,
    model_path: str | Path = "models/ripeness_model.keras",
    classes_path: str | Path = "models/ripeness_classes.json",
):
    if isinstance(image, (str, Path)):
        data = cv2.imread(str(image))
        if data is None:
            return {"status": "invalid", "ripeness": None, "confidence": 0.0}
    else:
        data = np.asarray(image)
        if data.ndim == 2:
            data = cv2.cvtColor(data, cv2.COLOR_GRAY2BGR)

    model_file = Path(model_path)
    class_file = Path(classes_path)
    if not model_file.exists() or not class_file.exists():
        return {
            "status": "model_unavailable",
            "ripeness": None,
            "confidence": 0.0,
            "message": "Ripeness model or class mapping has not been trained",
        }

    try:
        tf = load_tensorflow()
    except ImportError as exc:
        raise RuntimeError("TensorFlow is required for ripeness prediction") from exc

    model = tf.keras.models.load_model(model_file)
    class_names = json.loads(class_file.read_text(encoding="utf-8"))
    rgb = cv2.cvtColor(data, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (224, 224)).astype("float32") / 255.0
    probabilities = model.predict(np.expand_dims(rgb, axis=0), verbose=0)[0]
    index = int(np.argmax(probabilities))
    return {
        "status": "accepted",
        "ripeness": class_names[index],
        "confidence": float(probabilities[index]),
        "probabilities": {
            name: float(probability)
            for name, probability in zip(class_names, probabilities)
        },
    }
