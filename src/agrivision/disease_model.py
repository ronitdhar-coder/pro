from pathlib import Path
import json
import numpy as np

from .tensorflow_runtime import load_tensorflow


DEFAULT_IMAGE_SIZE = (224, 224)


def preprocess_image(image, target_size=DEFAULT_IMAGE_SIZE):
    import cv2

    if isinstance(image, (str, Path)):
        data = cv2.imread(str(image))
        if data is None:
            raise ValueError("Unable to read image")
    else:
        data = np.asarray(image)
        if data.ndim == 2:
            data = cv2.cvtColor(data, cv2.COLOR_GRAY2BGR)
    data = cv2.cvtColor(data, cv2.COLOR_BGR2RGB)
    data = cv2.resize(data, target_size)
    data = data.astype("float32") / 255.0
    return data


def validate_image(image, max_bytes: int = 10_000_000) -> tuple[bool, str]:
    import cv2

    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.exists():
            return False, "Image file was not found"
        if path.stat().st_size > max_bytes:
            return False, "Image exceeds the maximum allowed size"
        data = cv2.imread(str(path))
    else:
        data = np.asarray(image)
    if data is None or getattr(data, "size", 0) == 0:
        return False, "The uploaded image is invalid or corrupted"
    if data.ndim not in (2, 3):
        return False, "The uploaded image format is not supported"
    height, width = data.shape[:2]
    if height < 32 or width < 32:
        return False, "The image is too small; upload a clearer photo"
    return True, ""


def build_disease_model(class_count: int, architecture: str = "MobileNetV2"):
    try:
        tf = load_tensorflow()
    except ImportError as exc:
        raise RuntimeError("TensorFlow is required to build disease models") from exc

    if architecture.lower() == "efficientnetb0":
        base = tf.keras.applications.EfficientNetB0(
            include_top=False, weights="imagenet", input_shape=(224, 224, 3)
        )
    else:
        base = tf.keras.applications.MobileNetV2(
            include_top=False, weights="imagenet", input_shape=(224, 224, 3)
        )
    base.trainable = False
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(class_count, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_disease_model(
    train_dir: str | Path,
    validation_dir: str | Path,
    model_dir: str | Path = "models",
    architecture: str = "MobileNetV2",
    epochs: int = 10,
) -> dict:
    try:
        tf = load_tensorflow()
    except ImportError as exc:
        raise RuntimeError("TensorFlow is required to train disease models") from exc

    train = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=DEFAULT_IMAGE_SIZE,
        batch_size=32,
    )
    validation = tf.keras.utils.image_dataset_from_directory(
        validation_dir,
        image_size=DEFAULT_IMAGE_SIZE,
        batch_size=32,
    )
    class_names = train.class_names
    train = train.map(lambda image, label: (image / 255.0, label))
    validation = validation.map(lambda image, label: (image / 255.0, label))
    model = build_disease_model(len(class_names), architecture)
    history = model.fit(train, validation_data=validation, epochs=epochs)

    output = Path(model_dir)
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "disease_model.keras"
    model.save(model_path)
    (output / "disease_classes.json").write_text(
        json.dumps(class_names), encoding="utf-8"
    )
    return {
        "model_path": str(model_path),
        "class_names": class_names,
        "history": {key: [float(value) for value in values] for key, values in history.history.items()},
    }


def predict_disease(
    image,
    crop: str,
    model_path: str | Path = "models/disease_model.keras",
    classes_path: str | Path = "models/disease_classes.json",
    threshold: float = 0.70,
):
    valid, message = validate_image(image)
    if not valid:
        return {
            "status": "invalid",
            "disease": None,
            "confidence": 0.0,
            "message": message,
            "crop": crop,
        }

    try:
        tf = load_tensorflow()
    except ImportError as exc:
        raise RuntimeError("TensorFlow is required for disease prediction") from exc

    model_file = Path(model_path)
    class_file = Path(classes_path)
    if not model_file.exists() or not class_file.exists():
        return {
            "status": "model_unavailable",
            "disease": None,
            "confidence": 0.0,
            "message": "Disease model or class mapping has not been trained",
            "crop": crop,
        }

    model = tf.keras.models.load_model(model_file)
    class_names = json.loads(class_file.read_text(encoding="utf-8"))
    prepared = np.expand_dims(preprocess_image(image), axis=0)
    probabilities = model.predict(prepared, verbose=0)[0]
    index = int(np.argmax(probabilities))
    confidence = float(probabilities[index])
    status = "accepted" if confidence >= threshold else "uncertain"
    return {
        "status": status,
        "disease": class_names[index] if status == "accepted" else None,
        "confidence": confidence,
        "message": "" if status == "accepted" else "Uncertain result; upload a clearer photo",
        "crop": crop,
        "probabilities": {
            name: float(probability)
            for name, probability in zip(class_names, probabilities)
        },
    }
