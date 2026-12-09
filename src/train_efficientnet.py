"""
FINAL transfer-learning model: EfficientNetB0 + the ANN head (best of the models compared).

Same data, same two-phase protocol and same head as the MobileNetV2 model so
the two backbones can be compared fairly. After training the model is
evaluated on the held-out test set and the results are saved to reports/.

Usage:
    python src/train_efficientnet.py
"""
import json
import os

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, top_k_accuracy_score
from tensorflow.keras import layers, models

from config import (DENSE_UNITS, DROPOUT, IMG_SIZE, LR_FINE, LR_HEAD, MODEL_PATH_EFFNET, REPORTS_DIR, SEED)
from data_loader import load_datasets
from preprocessing import augmentation_layer

EPOCHS_HEAD, EPOCHS_FINE, FINE_TUNE_AT = 6, 5, 160
MODEL_PATH = MODEL_PATH_EFFNET


def build(num_classes):
    base = tf.keras.applications.EfficientNetB0(input_shape=IMG_SIZE + (3,), include_top=False,
                                                weights="imagenet")  # has its own input scaling (0-255 in)
    base.trainable = False
    inputs = layers.Input(shape=IMG_SIZE + (3,), name="image")
    x = augmentation_layer()(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(DENSE_UNITS, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(DROPOUT)(x)
    out = layers.Dense(num_classes, activation="softmax", name="output")(x)
    return models.Model(inputs, out, name="FoodCNN_EfficientNetB0"), base


def compile_(m, lr):
    m.compile(optimizer=tf.keras.optimizers.Adam(lr),
              loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
              metrics=["accuracy", tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_acc")])


def cbs():
    return [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, verbose=1)]


def main():
    tf.keras.utils.set_random_seed(SEED)
    train_ds, val_ds, test_ds, names = load_datasets()
    model, base = build(len(names))
    print("params:", model.count_params())
    compile_(model, LR_HEAD)
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_HEAD, callbacks=cbs())
    base.trainable = True
    for l in base.layers[:FINE_TUNE_AT]:
        l.trainable = False
    for l in base.layers:
        if isinstance(l, tf.keras.layers.BatchNormalization):
            l.trainable = False
    compile_(model, LR_FINE)
    n_tr = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    print("fine-tune trainable params:", n_tr)
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FINE, callbacks=cbs())
    model.save(MODEL_PATH)

    y_true, probs = [], []
    for x, y in test_ds:
        probs.append(model.predict_on_batch(x)); y_true.append(np.argmax(y.numpy(), 1))
    probs, y_true = np.concatenate(probs), np.concatenate(y_true)
    pred = probs.argmax(1)
    rep = classification_report(y_true, pred, target_names=names, output_dict=True, zero_division=0)
    out = {"accuracy": float((pred == y_true).mean()),
           "top3": float(top_k_accuracy_score(y_true, probs, k=3, labels=range(len(names)))),
           "macro_precision": rep["macro avg"]["precision"], "macro_recall": rep["macro avg"]["recall"],
           "macro_f1": rep["macro avg"]["f1-score"], "params": int(model.count_params()),
           "trainable_phase2": int(n_tr),
           "history": {k: [float(v) for v in h1.history[k] + h2.history[k]] for k in h1.history if k != "learning_rate"},
           "report": rep, "confusion": confusion_matrix(y_true, pred).tolist(), "classes": names}
    with open(os.path.join(REPORTS_DIR, "metrics_efficientnetb0.json"), "w") as f:
        json.dump(out, f, indent=1)
    np.savez(os.path.join(REPORTS_DIR, "test_probs_efficientnetb0.npz"), probs=probs, y=y_true)
    print("TEST accuracy %.4f top3 %.4f macroF1 %.4f" % (out["accuracy"], out["top3"], out["macro_f1"]))


if __name__ == "__main__":
    main()
