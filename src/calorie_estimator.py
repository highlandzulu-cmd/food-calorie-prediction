"""
Module 5 - Calorie estimation.

The CNN only predicts the food CATEGORY. Calories are then looked up in a
nutrition database (data/nutrition_database.csv) and scaled by the serving
size the user selects. This is a database-based ESTIMATE, not a measurement:
portion size, oil, sugar and recipe all change the real value.
"""
from dataclasses import dataclass

import pandas as pd

from config import CALORIE_CSV


@dataclass
class NutritionEstimate:
    food: str
    display_name: str
    grams: float
    calories: float
    protein_g: float
    carbs_g: float
    fat_g: float
    serving_desc: str
    servings: float


class CalorieEstimator:
    def __init__(self, csv_path: str = CALORIE_CSV):
        self.db = pd.read_csv(csv_path).set_index("food")

    def has(self, food: str) -> bool:
        return food in self.db.index

    def info(self, food: str) -> dict:
        return self.db.loc[food].to_dict()

    def estimate(self, food: str, servings: float = 1.0, grams: float | None = None) -> NutritionEstimate:
        """Estimate nutrition for `servings` typical servings, or an explicit weight in grams."""
        row = self.db.loc[food]
        g = float(grams) if grams is not None else float(row.serving_g) * servings
        f = g / 100.0
        return NutritionEstimate(
            food=food, display_name=row.display_name, grams=round(g, 1),
            calories=round(row.kcal_per_100g * f, 1),
            protein_g=round(row.protein_g_100g * f, 1),
            carbs_g=round(row.carbs_g_100g * f, 1),
            fat_g=round(row.fat_g_100g * f, 1),
            serving_desc=row.serving_desc,
            servings=round(g / float(row.serving_g), 2),
        )
