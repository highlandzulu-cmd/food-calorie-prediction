"""
Experiment - "Why CNN instead of a basic ANN?"

Trains the plain ANN (MLP on raw pixels) and a small from-scratch CNN for the
same number of epochs on the same data, evaluates both on the test set and
writes reports/model_comparison.json. The transfer-learning CNN result is read
from reports/metrics.json (produced by evaluate.py).

Usage:
    python src/compare_models.py --epochs 10
"""
import argparse
import json
import os

import tensorflow as tf

from config import REPORTS_DIR, SEED
from data_loader import load_datasets
from model import build_baseline_ann, build_scratch_cnn


def run(builder, epochs, train_ds, val_ds, test_ds, n):
    tf.keras.utils.set_random_seed(SEED)
    model = builder(n)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=epochs, verbose=2,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
    _, acc = model.evaluate(test_ds, verbose=0)
    return {"model": model.name, "params": int(model.count_params()), "test_accuracy": float(acc)}


def main(epochs):
    train_ds, val_ds, test_ds, names = load_datasets()
    results = [run(b, epochs, train_ds, val_ds, test_ds, len(names))
               for b in (build_baseline_ann, build_scratch_cnn)]
    mpath = os.path.join(REPORTS_DIR, "mobilenetv2", "metrics.json")
    if os.path.exists(mpath):
        with open(mpath) as f:
            results.append({"model": "FoodCNN_MobileNetV2 (transfer learning)",
                            "test_accuracy": json.load(f)["accuracy"]})
    for r in results:
        print(f"{r['model']:45s} test acc = {r['test_accuracy']:.4f}")
    with open(os.path.join(REPORTS_DIR, "model_comparison.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--epochs", type=int, default=10)
    main(p.parse_args().epochs)
