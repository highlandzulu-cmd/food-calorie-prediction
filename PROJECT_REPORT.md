# Food Image-Based Calorie Estimation and Food Category Prediction

The full written reports are the two Word files in this folder:

* `Food_Calorie_Prediction_Report.docx` – IEEE-style paper (two-column, with figures, tables and references)
* `Food_Image_Calorie_Project_Report_Updated.docx` – college project report with all values filled in from real runs

## Summary

A CNN backbone (EfficientNetB0, ImageNet pre-trained) plus a fully-connected ANN head (Dense 256 + ReLU, batch norm, dropout 0.3,
20-way softmax) predicts the food category from a photo. A nutrition table (`data/nutrition_database.csv`) turns the predicted
category and a chosen serving size into calories, protein, carbohydrate and fat. The CNN does **not** measure calories.

* **Data:** Indian Food Images dataset (Hugging Face), 20 classes; 86 exact duplicates removed (25 leaked between train and test) → 6,183 images
  (4,457 train / 786 validation / 940 test).
* **Training:** 224×224 input, augmentation (flip, rotation, zoom, contrast, translation), Adam, categorical cross-entropy with label
  smoothing 0.05; Phase 1 trains the head (6 epochs, lr 1e-3), Phase 2 fine-tunes the top layers (5 epochs, lr 1e-5). CPU only (MacBook Air).
* **Results on the 940 test images:** EfficientNetB0 85.85% accuracy, 95.74% top-3, macro F1 0.858 (MobileNetV2 82.98%, CNN from scratch
  45.11%, basic ANN 11.38%). Predictions with confidence ≥ 0.70 are 95.9% accurate and cover 75.4% of images.
* **Calorie error caused by misclassification:** 28.3 kcal per serving on average (database serving values as reference).
* **Limitations:** closed set of 20 foods, similar-looking dishes are confused (chapati/butter naan, samosa/kathi roll), approximate nutrition
  values, single training run per model, clear overfitting (97.9% train vs 88.5% validation accuracy).

See `README.md` for how to run training, evaluation and the Streamlit app.
