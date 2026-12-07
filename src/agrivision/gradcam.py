from pathlib import Path
import numpy as np
import cv2

from .tensorflow_runtime import load_tensorflow


def generate_heatmap(model, image, class_index=None):
    try:
        tf = load_tensorflow()
    except ImportError as exc:
        raise RuntimeError("TensorFlow is required for Grad-CAM") from exc

    if isinstance(model, (str, Path)):
        model = tf.keras.models.load_model(model)
    if isinstance(image, (str, Path)):
        original = cv2.imread(str(image))
        if original is None:
            raise ValueError("Unable to read image")
    else:
        original = np.asarray(image)
        if original.dtype != np.uint8:
            original = np.clip(original * 255.0, 0, 255).astype("uint8")

    rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (224, 224)).astype("float32") / 255.0
    inputs = np.expand_dims(resized, axis=0)

    backbone_index = next(
        (
            index
            for index, layer in enumerate(model.layers)
            if isinstance(layer, tf.keras.Model)
            and len(layer.output.shape) == 4
            and any(
                isinstance(inner, tf.keras.layers.Conv2D)
                for inner in layer.layers
            )
        ),
        None,
    )
    if backbone_index is None:
        conv_layers = [
            layer for layer in model.layers
            if isinstance(layer, tf.keras.layers.Conv2D)
        ]
        if not conv_layers:
            raise RuntimeError("No convolutional feature map is available for Grad-CAM")
        conv_layer = conv_layers[-1]
        feature_model = tf.keras.Model(model.inputs, conv_layer.output)
        head_layers = model.layers[model.layers.index(conv_layer) + 1:]
    else:
        feature_model = model.layers[backbone_index]
        head_layers = model.layers[backbone_index + 1:]
    if not head_layers:
        raise RuntimeError("Model has no classification head after its convolutional backbone")
    head_input = tf.keras.Input(shape=feature_model.output.shape[1:])
    head_output = head_input
    for layer in head_layers:
        if isinstance(layer, tf.keras.layers.Dropout):
            head_output = layer(head_output, training=False)
        else:
            head_output = layer(head_output)
    head_model = tf.keras.Model(head_input, head_output)

    with tf.GradientTape() as tape:
        conv_output = feature_model(inputs, training=False)
        tape.watch(conv_output)
        predictions = head_model(conv_output, training=False)
        if class_index is None:
            class_index = int(tf.argmax(predictions[0]))
        class_score = predictions[:, class_index]
    gradients = tape.gradient(class_score, conv_output)
    if gradients is None:
        raise RuntimeError("Unable to calculate Grad-CAM gradients")
    pooled = tf.reduce_mean(gradients, axis=(0, 1, 2))
    conv_output = conv_output[0]
    heatmap = tf.reduce_sum(conv_output * pooled, axis=-1).numpy()
    heatmap = np.maximum(heatmap, 0)
    if heatmap.max() > 0:
        heatmap /= heatmap.max()

    heatmap = cv2.resize(heatmap, (original.shape[1], original.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)
    return overlay, heatmap
