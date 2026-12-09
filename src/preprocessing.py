"""
Module 2 - Image preprocessing.

The SAME function is used during training, evaluation and in the app so that
an uploaded photo is resized and normalised exactly like the training images.
"""
import numpy as np
import tensorflow as tf
from PIL import Image

from config import IMG_SIZE

ALLOWED_EXT = {".jpg", ".jpeg", ".png"}


def load_image(file_or_path) -> Image.Image:
    """Open a JPG/JPEG/PNG file (path or file-like) as an RGB PIL image."""
    img = Image.open(file_or_path)
    return img.convert("RGB")


def image_to_array(img: Image.Image) -> np.ndarray:
    """Resize to 224x224 and return a float32 array with shape (1, 224, 224, 3).

    Pixel values are kept in [0, 255]; the model contains its own
    normalisation layer (MobileNetV2 `preprocess_input`, which scales pixels
    to [-1, 1]), so training and inference can never get out of sync.
    """
    img = img.resize(IMG_SIZE, Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def augmentation_layer() -> tf.keras.Sequential:
    """Random data augmentation applied only while training."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.15),
            tf.keras.layers.RandomContrast(0.15),
            tf.keras.layers.RandomTranslation(0.1, 0.1),
        ],
        name="data_augmentation",
    )
