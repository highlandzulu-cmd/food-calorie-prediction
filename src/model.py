"""
Module 3c - Neural network architectures.

1. build_transfer_cnn  - MAIN MODEL. MobileNetV2 CNN (pre-trained on ImageNet)
   used as a feature extractor + a fully-connected ANN classification head.

       Input 224x224x3
         -> data augmentation (train only)
         -> MobileNetV2 preprocess (scale pixels to [-1, 1])
         -> MobileNetV2 convolution + pooling blocks  (feature extraction)
         -> GlobalAveragePooling2D
         -> Dense(256, ReLU) -> BatchNorm -> Dropout   (hidden ANN layer)
         -> Dense(num_classes, Softmax)                (output layer)

2. build_scratch_cnn   - a small CNN trained from scratch (Conv -> ReLU ->
   MaxPool blocks). Shows the classic CNN building blocks.

3. build_baseline_ann  - a plain multilayer perceptron on flattened pixels.
   Used to answer "Why CNN instead of a basic ANN?" with real numbers.
"""
import tensorflow as tf
from tensorflow.keras import layers, models

from config import DENSE_UNITS, DROPOUT, IMG_SIZE
from preprocessing import augmentation_layer

INPUT_SHAPE = IMG_SIZE + (3,)


def build_transfer_cnn(num_classes: int):
    base = tf.keras.applications.MobileNetV2(
        input_shape=INPUT_SHAPE, include_top=False, weights="imagenet")
    base.trainable = False  # phase 1: freeze the convolutional base

    inputs = layers.Input(shape=INPUT_SHAPE, name="image")
    x = augmentation_layer()(inputs)
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="normalize")(x)  # [-1, 1]
    x = base(x, training=False)  # keep BatchNorm stats frozen
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(DENSE_UNITS, activation="relu", name="hidden_dense")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(DROPOUT)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)
    return models.Model(inputs, outputs, name="FoodCNN_MobileNetV2"), base


def build_scratch_cnn(num_classes: int, size=(128, 128)):
    inputs = layers.Input(shape=INPUT_SHAPE)
    x = layers.Resizing(*size)(inputs)
    x = augmentation_layer()(x)
    x = layers.Rescaling(1.0 / 255)(x)
    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs, outputs, name="ScratchCNN")


def build_baseline_ann(num_classes: int, size=(64, 64)):
    inputs = layers.Input(shape=INPUT_SHAPE)
    x = layers.Resizing(*size)(inputs)
    x = layers.Rescaling(1.0 / 255)(x)
    x = layers.Flatten()(x)                       # input layer: raw pixels
    x = layers.Dense(512, activation="relu")(x)   # hidden layer 1
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation="relu")(x)   # hidden layer 2
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)  # output
    return models.Model(inputs, outputs, name="BaselineANN_MLP")
