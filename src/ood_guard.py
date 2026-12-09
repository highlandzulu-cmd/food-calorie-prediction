"""
Guardrail: decide whether an image looks like one of the 20 trained foods at all.

A softmax classifier ALWAYS names one of its classes, even for an empty plate or a car. Softmax confidence alone does
not fix this (an empty plate scored ~90 % "masala chai"), so we also look at the image's position in the network's
feature space: the 256-d hidden-layer embedding is compared with the per-class means of the TRAINING images using the
Mahalanobis distance. Images far from every food class are rejected ("not a known food").

    python src/ood_guard.py fit        # fit on train images, calibrate the threshold on validation images
"""
import json
import os
import sys

import numpy as np
import tensorflow as tf

from config import MODEL_PATH, MODELS_DIR, CLASSES_PATH

GUARD_PATH = os.path.join(MODELS_DIR, "ood_guard.npz")
FEATURE_LAYER = "batch_normalization"      # 256-d embedding just before dropout + softmax
ACCEPT_PERCENTILE = 97.0                   # accept 97 % of unseen in-distribution (validation) images
MIN_CONFIDENCE = 0.40                      # below this top-1 probability we never trust the prediction


def feature_model(model):
    return tf.keras.Model(model.input, [model.get_layer(FEATURE_LAYER).output, model.output])


class OODGuard:
    def __init__(self, path=GUARD_PATH):
        d = np.load(path)
        self.means, self.prec = d["means"], d["prec"]
        self.threshold, self.min_conf = float(d["threshold"]), float(d["min_conf"])

    def distance(self, feats):
        """Smallest squared Mahalanobis distance to any class mean. feats: (N, 256)."""
        diff = feats[:, None, :] - self.means[None, :, :]               # N x C x D
        return np.einsum("ncd,de,nce->nc", diff, self.prec, diff).min(axis=1)

    def check(self, feats, probs):
        """Return (accepted: bool array, distance array, reason list)."""
        dist = self.distance(feats)
        conf = probs.max(axis=1)
        ok_dist, ok_conf = dist <= self.threshold, conf >= self.min_conf
        reasons = ["" if (a and b) else ("looks unlike any known food" if not a else "model is not confident")
                   for a, b in zip(ok_dist, ok_conf)]
        return ok_dist & ok_conf, dist, reasons


def fit():
    from data_loader import load_datasets
    train_ds, val_ds, _, names = load_datasets()
    fm = feature_model(tf.keras.models.load_model(MODEL_PATH))

    def extract(ds):
        F, Y = [], []
        for x, y in ds:
            f, _ = fm(x, training=False)
            F.append(f.numpy()); Y.append(np.argmax(y.numpy(), 1))
        return np.concatenate(F), np.concatenate(Y)

    Ft, Yt = extract(train_ds); Fv, Yv = extract(val_ds)
    means = np.stack([Ft[Yt == c].mean(0) for c in range(len(names))])
    centred = Ft - means[Yt]
    cov = centred.T @ centred / len(Ft)
    cov += 1e-2 * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])      # shrinkage for stability
    prec = np.linalg.inv(cov)
    g = OODGuard.__new__(OODGuard); g.means, g.prec = means, prec
    dv = g.distance(Fv)
    thr = float(np.percentile(dv, ACCEPT_PERCENTILE))
    np.savez(GUARD_PATH, means=means, prec=prec, threshold=thr, min_conf=MIN_CONFIDENCE)
    print(f"fitted on {len(Ft)} train images; threshold={thr:.2f} (val accept {ACCEPT_PERCENTILE}%); val dist median={np.median(dv):.2f}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "fit":
        fit()
