# Food Image-Based Calorie Estimation & Food Category Prediction

An ANN & Deep Learning project. A **Convolutional Neural Network** (EfficientNetB0,
transfer learning; MobileNetV2 is kept as a lighter alternative) with a **fully-connected ANN classification head** predicts the
food category from a photo, and a **nutrition database** turns that category and a
chosen portion into an approximate calorie (and protein / carbs / fat) estimate.
A Streamlit web app ties it together.

```
Upload image → Preprocess (224×224, normalise) → CNN + ANN head → category + confidence
             → Calorie lookup (nutrition_database.csv × serving size) → Display results
```

## Project structure

| Path | Module (from the project brief) |
|---|---|
| `app.py` | 1. Image upload + 6. Result display (Streamlit UI) |
| `src/preprocessing.py` | 2. Preprocessing: resize, array conversion, augmentation |
| `src/download_dataset.py`, `src/check_duplicates.py`, `src/data_loader.py` | 3. Dataset: download, de-duplicate, train / val / test pipelines |
| `src/model.py` | 3. Network architectures (transfer CNN, scratch CNN, baseline ANN) |
| `src/train_efficientnet.py` | 3. Training of the FINAL model: EfficientNetB0 + ANN head (2-phase transfer learning) |
| `src/train.py` | Training of the lighter alternative: MobileNetV2 + ANN head |
| `src/eval_baselines.py` | Trains/evaluates the basic ANN and CNN-from-scratch baselines |
| `src/predict.py` | 4. Food classification: category + confidence (CLI too) |
| `src/calorie_estimator.py`, `data/nutrition_database.csv` | 5. Calorie estimation |
| `src/evaluate.py` | Evaluation: accuracy, precision, recall, F1, confusion matrix |
| `src/compare_models.py` | Experiment: basic ANN vs CNN vs transfer-learning CNN |
| `src/config.py` | Paths and hyper-parameters |
| `models/` | Trained models (`food_cnn_efficientnetb0.keras` = final, `food_cnn_mobilenetv2.keras`) + `class_names.json` |
| `reports/` | Metrics, classification report, confusion matrix, training curves |
| `PROJECT_REPORT.md` | Full written report (method, results, limitations, viva) |

## Dataset

[Indian Food Images](https://huggingface.co/datasets/rajistics/indian_food_images) —
20 categories (burger, butter naan, chai, chapati, chole bhature, dal makhani, dhokla,
fried rice, idli, jalebi, kathi rolls, kadai paneer, kulfi, masala dosa, momos,
pani puri, pakode, pav bhaji, pizza, samosa), 6,269 images with an official train/test
split. `check_duplicates.py` removed 86 exact duplicate images, 25 of which appeared in
**both** train and test (data leakage). 15 % of the training folder is held out for
validation; the test folder is used only once, for the final evaluation.

## Setup and run

Python 3.10–3.12 is required (TensorFlow does not support 3.13+ yet).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

```bash
python src/download_dataset.py        # ~1.6 GB download, saves ~6k small JPGs
cd src && python check_duplicates.py --remove && cd ..
python src/train_efficientnet.py      # final model, ~25 min on an Apple-silicon CPU
python src/train.py                   # optional: MobileNetV2 alternative, ~22 min
python src/eval_baselines.py          # optional: basic ANN + CNN-from-scratch baselines
python src/evaluate.py                # writes reports/
```

```bash
streamlit run app.py
```

Command-line prediction:

```bash
python src/predict.py some_food.jpg --servings 2
```

## Results (940 held-out test images, 20 classes)

| Model | Test accuracy | Top-3 | Macro F1 |
|---|---|---|---|
| Basic ANN (MLP) | 11.38% | 26.28% | 0.035 |
| CNN from scratch | 45.11% | 71.28% | 0.429 |
| MobileNetV2 + ANN head | 82.98% | 92.98% | 0.828 |
| **EfficientNetB0 + ANN head (final)** | **85.85%** | **95.74%** | **0.858** |

Each model was trained once (seed 42); the 2.9-point gap between the two transfer-learning models is about the size of the
test-set uncertainty (±2.2 points). `src/config.py` selects the model used by the app (`MODEL_PATH`).

## Guardrail against non-food images

A softmax classifier always names one of its classes, so an empty plate can be labelled "masala chai". `src/ood_guard.py` therefore
rejects images whose 256-d hidden features are far (Mahalanobis distance) from every trained food class, or whose top confidence is
below 40 %. The threshold is calibrated on validation images (`python src/ood_guard.py fit`; evaluated with `src/ood_eval.py`).
On the test set about 90 % of real food photos are accepted, while an empty plate and ~97 % of 2,000 CIFAR-100 non-food images are
rejected. Rejected images show no category or calories in the app.

## Dataset

The photos are **not** stored in this repository. Run `python src/download_dataset.py`, then `cd src && python check_duplicates.py --remove`
(removes 86 duplicate images, 25 of which leaked between train and test) to recreate `data/images/`.

## Adding your own food categories

Put images in `data/images/train/<new_class>/` and `data/images/test/<new_class>/`
(≥150 train images recommended), add a row for `<new_class>` to
`data/nutrition_database.csv`, then re-run `train.py` and `evaluate.py`.

## Important note on calories

The CNN predicts the **category only**. Calories come from the nutrition table
(typical Indian-restaurant / home recipes; approximate values) multiplied by the
portion chosen in the app. It is an estimate — oil, sugar, recipe and portion size
change the real value.
