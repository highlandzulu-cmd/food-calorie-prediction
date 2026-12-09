"""
Module 3d - Training.

Two-phase transfer learning (MobileNetV2 backbone, the lighter alternative model):
  Phase 1  freeze MobileNetV2, train only the new ANN head   (Adam, lr=1e-3)
  Phase 2  unfreeze the top MobileNetV2 layers, fine-tune    (Adam, lr=1e-5)

Loss: categorical cross-entropy (one-hot labels, softmax output).
Weights are updated by back-propagation + the Adam optimiser.

Usage:
    python src/train.py                 # full training
    python src/train.py --quick         # 1+1 epochs, smoke test
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import tensorflow as tf  # noqa: E402

from config import (CLASSES_PATH, EPOCHS_FINE, EPOCHS_HEAD, FINE_TUNE_AT,  # noqa: E402
                    LR_FINE, LR_HEAD, MODEL_PATH_MOBILENET as MODEL_PATH, MODELS_DIR, REPORTS_DIR, SEED)
from data_loader import load_datasets  # noqa: E402
from model import build_transfer_cnn  # noqa: E402


def compile_model(model, lr):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy",
                 tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_acc")],
    )


def callbacks():
    return [
        tf.keras.callbacks.ModelCheckpoint(MODEL_PATH, monitor="val_accuracy",
                                           save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                         restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3,
                                             patience=2, verbose=1),
    ]


def plot_history(histories, path):
    acc, val_acc, loss, val_loss = [], [], [], []
    for h in histories:
        acc += h.history["accuracy"]; val_acc += h.history["val_accuracy"]
        loss += h.history["loss"]; val_loss += h.history["val_loss"]
    split = len(histories[0].history["accuracy"])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for a, (tr, va, name) in zip(ax, [(acc, val_acc, "Accuracy"), (loss, val_loss, "Loss")]):
        epochs = range(1, len(tr) + 1)
        a.plot(epochs, tr, "o-", label="train")
        a.plot(epochs, va, "s-", label="validation")
        a.axvline(split + 0.5, color="gray", ls="--", lw=1)
        a.text(split + 0.6, a.get_ylim()[1] * 0.97, "fine-tuning", va="top", fontsize=9, color="gray")
        a.set_title(f"{name} per epoch"); a.set_xlabel("epoch"); a.legend(); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main(quick=False):
    tf.keras.utils.set_random_seed(SEED)
    os.makedirs(MODELS_DIR, exist_ok=True); os.makedirs(REPORTS_DIR, exist_ok=True)

    train_ds, val_ds, _, class_names = load_datasets()
    with open(CLASSES_PATH, "w") as f:
        json.dump(class_names, f, indent=2)
    print(f"{len(class_names)} classes:", class_names)

    model, base = build_transfer_cnn(len(class_names))
    model.summary()

    # ---------------- Phase 1: train the ANN head ----------------
    compile_model(model, LR_HEAD)
    h1 = model.fit(train_ds, validation_data=val_ds,
                   epochs=1 if quick else EPOCHS_HEAD, callbacks=callbacks())

    # ---------------- Phase 2: fine-tune top CNN layers ----------------
    base.trainable = True
    for layer in base.layers[:FINE_TUNE_AT]:
        layer.trainable = False
    for layer in base.layers:  # keep BatchNorm frozen while fine-tuning
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    compile_model(model, LR_FINE)
    trainable = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    print(f"Fine-tuning from layer {FINE_TUNE_AT}: {trainable:,} trainable params")
    h2 = model.fit(train_ds, validation_data=val_ds,
                   epochs=1 if quick else EPOCHS_FINE, callbacks=callbacks())

    model.save(MODEL_PATH)  # best weights restored by EarlyStopping
    plot_history([h1, h2], os.path.join(REPORTS_DIR, "training_curves.png"))
    hist = {k: [float(v) for v in h1.history[k] + h2.history[k]] for k in h1.history if k != "learning_rate"}
    with open(os.path.join(REPORTS_DIR, "training_history.json"), "w") as f:
        json.dump(hist, f, indent=2)
    print("Saved model to", MODEL_PATH)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    main(p.parse_args().quick)
