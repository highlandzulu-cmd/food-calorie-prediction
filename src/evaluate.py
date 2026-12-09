"""
Module 7 - Model evaluation on the held-out TEST set.

Reports accuracy, precision, recall, F1-score (per class + macro/weighted),
top-3 accuracy and draws a confusion matrix.

Usage:
    python src/evaluate.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
import tensorflow as tf  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report,  # noqa: E402
                             confusion_matrix, precision_recall_fscore_support,
                             top_k_accuracy_score)

from config import MODEL_PATH, REPORTS_DIR  # noqa: E402
from data_loader import load_datasets  # noqa: E402


def main():
    _, _, test_ds, class_names = load_datasets()
    model = tf.keras.models.load_model(MODEL_PATH)

    y_true, probs = [], []
    for x, y in test_ds:
        probs.append(model.predict_on_batch(x))
        y_true.append(np.argmax(y.numpy(), axis=1))
    probs = np.concatenate(probs); y_true = np.concatenate(y_true)
    y_pred = probs.argmax(axis=1)

    acc = accuracy_score(y_true, y_pred)
    top3 = top_k_accuracy_score(y_true, probs, k=3, labels=range(len(class_names)))
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    pw, rw, f1w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    report = classification_report(y_true, y_pred, target_names=class_names, digits=3, zero_division=0)

    print(f"\nTest images: {len(y_true)}")
    print(f"Accuracy      : {acc:.4f}")
    print(f"Top-3 accuracy: {top3:.4f}")
    print(f"Macro  P/R/F1 : {p:.4f} / {r:.4f} / {f1:.4f}")
    print(f"Weighted P/R/F1: {pw:.4f} / {rw:.4f} / {f1w:.4f}\n")
    print(report)

    os.makedirs(REPORTS_DIR, exist_ok=True)
    with open(os.path.join(REPORTS_DIR, "classification_report.txt"), "w") as f:
        f.write(f"Test images: {len(y_true)}\nAccuracy: {acc:.4f}\nTop-3 accuracy: {top3:.4f}\n\n{report}")
    with open(os.path.join(REPORTS_DIR, "metrics.json"), "w") as f:
        json.dump({"test_images": int(len(y_true)), "accuracy": acc, "top3_accuracy": top3,
                   "macro_precision": p, "macro_recall": r, "macro_f1": f1,
                   "weighted_precision": pw, "weighted_recall": rw, "weighted_f1": f1w}, f, indent=2)

    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(cm_norm, annot=cm, fmt="d", cmap="Blues", cbar_kws={"label": "row-normalised"},
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix - test set (accuracy {acc:.1%})")
    plt.xticks(rotation=45, ha="right"); fig.tight_layout()
    fig.savefig(os.path.join(REPORTS_DIR, "confusion_matrix.png"), dpi=130); plt.close(fig)

    # most confused pairs - useful for the "limitations" section
    off = cm.copy(); np.fill_diagonal(off, 0)
    pairs = sorted(((off[i, j], class_names[i], class_names[j]) for i in range(len(cm))
                    for j in range(len(cm)) if off[i, j]), reverse=True)[:8]
    print("Most confused (actual -> predicted):")
    for n, a, b in pairs:
        print(f"  {a:15s} -> {b:15s} {n}")
    print("Reports written to", REPORTS_DIR)


if __name__ == "__main__":
    main()
