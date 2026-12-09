"""
Module 4 - Food classification (+ calorie lookup) from the command line.

Usage:
    python src/predict.py path/to/food.jpg [--servings 2]
"""
import argparse
import json
import os

import numpy as np
import tensorflow as tf

from calorie_estimator import CalorieEstimator
from config import CLASSES_PATH, MODEL_PATH
from ood_guard import GUARD_PATH, OODGuard, feature_model
from preprocessing import image_to_array, load_image


class FoodClassifier:
    def __init__(self, model_path=MODEL_PATH, classes_path=CLASSES_PATH, use_guard=True):
        self.model = tf.keras.models.load_model(model_path)
        with open(classes_path) as f:
            self.class_names = json.load(f)
        self.fm = feature_model(self.model) if use_guard and os.path.exists(GUARD_PATH) else None
        self.guard = OODGuard() if self.fm is not None else None

    def predict(self, img, top_k=3):
        """Return [(class_name, probability), ...] sorted by probability."""
        return self.analyse(img, top_k)["top"]

    def analyse(self, img, top_k=5):
        """Full result: top-k list plus a guardrail verdict.

        `is_food` is False when the image does not look like any of the trained foods (the classifier would
        otherwise still name one of its 20 classes). Callers must then NOT show a category or calories.
        """
        x = image_to_array(img)
        if self.fm is not None:
            feats, probs = self.fm(x, training=False)
            feats, probs = feats.numpy(), probs.numpy()
            ok, dist, why = self.guard.check(feats, probs)
            is_food, reason, distance = bool(ok[0]), why[0], float(dist[0])
        else:
            probs = self.model.predict(x, verbose=0); is_food, reason, distance = True, "", 0.0
        probs = probs[0]
        idx = np.argsort(probs)[::-1][:top_k]
        return {"top": [(self.class_names[i], float(probs[i])) for i in idx],
                "is_food": is_food, "reason": reason, "distance": distance}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--servings", type=float, default=1.0)
    args = ap.parse_args()

    clf, est = FoodClassifier(), CalorieEstimator()
    res = clf.analyse(load_image(args.image), top_k=3)
    preds = res["top"]
    food, conf = preds[0]
    if not res["is_food"]:
        print("NOT RECOGNISED: this image does not look like one of the 20 foods this model knows "
              f"({res['reason']}).")
        print("No category or calories are given. Closest (unreliable) guesses:",
              ", ".join(f"{c} {p:.1%}" for c, p in preds))
        return
    n = est.estimate(food, servings=args.servings)
    print(f"Predicted food category : {n.display_name}")
    print(f"Classification confidence: {conf:.1%}")
    print(f"Estimated calories      : {n.calories:.0f} kcal "
          f"({n.servings:g} x {n.serving_desc}, ~{n.grams:g} g)")
    print(f"Protein / Carbs / Fat   : {n.protein_g} g / {n.carbs_g} g / {n.fat_g} g")
    print("Top-3:", ", ".join(f"{c} {p:.1%}" for c, p in preds))


if __name__ == "__main__":
    main()
