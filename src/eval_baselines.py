"""
Train the two baselines (basic ANN and CNN from scratch) exactly as in compare_models.py
(seed 42, <= 8 epochs, early stopping) and save FULL test metrics (accuracy, top-3,
precision, recall, F1, per-class report, confusion matrix) to reports/metrics_baselines.json.
"""
import json
import os

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, top_k_accuracy_score

from config import REPORTS_DIR, SEED
from data_loader import load_datasets
from model import build_baseline_ann, build_scratch_cnn


def run(builder, train_ds, val_ds, test_ds, names, epochs=8):
    tf.keras.utils.set_random_seed(SEED)
    m = builder(len(names))
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="categorical_crossentropy", metrics=["accuracy"])
    m.fit(train_ds, validation_data=val_ds, epochs=epochs, verbose=2,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
    y, p = [], []
    for x, yy in test_ds:
        p.append(m.predict_on_batch(x)); y.append(np.argmax(yy.numpy(), 1))
    p, y = np.concatenate(p), np.concatenate(y); pr = p.argmax(1)
    rep = classification_report(y, pr, target_names=names, output_dict=True, zero_division=0)
    return {"model": m.name, "params": int(m.count_params()), "accuracy": float((pr == y).mean()),
            "top3": float(top_k_accuracy_score(y, p, k=3, labels=range(len(names)))),
            "macro_precision": rep["macro avg"]["precision"], "macro_recall": rep["macro avg"]["recall"],
            "macro_f1": rep["macro avg"]["f1-score"], "report": rep, "confusion": confusion_matrix(y, pr).tolist()}


if __name__ == "__main__":
    train_ds, val_ds, test_ds, names = load_datasets()
    out = {"ann": run(build_baseline_ann, train_ds, val_ds, test_ds, names),
           "scratch_cnn": run(build_scratch_cnn, train_ds, val_ds, test_ds, names), "classes": names}
    with open(os.path.join(REPORTS_DIR, "metrics_baselines.json"), "w") as f:
        json.dump(out, f, indent=1)
    for k in ("ann", "scratch_cnn"):
        print(k, {a: round(out[k][a], 4) for a in ("accuracy", "top3", "macro_precision", "macro_recall", "macro_f1")})
