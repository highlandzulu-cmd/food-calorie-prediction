"""Central configuration shared by every module (paths + hyper-parameters)."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
IMAGES_DIR = os.path.join(DATA_DIR, "images")
TRAIN_DIR = os.path.join(IMAGES_DIR, "train")
TEST_DIR = os.path.join(IMAGES_DIR, "test")
CALORIE_CSV = os.path.join(DATA_DIR, "nutrition_database.csv")

MODELS_DIR = os.path.join(ROOT, "models")
REPORTS_DIR = os.path.join(ROOT, "reports")
MODEL_PATH_MOBILENET = os.path.join(MODELS_DIR, "food_cnn_mobilenetv2.keras")   # lighter alternative
MODEL_PATH_EFFNET = os.path.join(MODELS_DIR, "food_cnn_efficientnetb0.keras")     # final (best) model
MODEL_PATH = MODEL_PATH_EFFNET                                                   # used by app, predict, evaluate
CLASSES_PATH = os.path.join(MODELS_DIR, "class_names.json")

# ---- Image preprocessing ----
IMG_SIZE = (224, 224)      # MobileNetV2 input size (224 x 224 RGB)
CHANNELS = 3

# ---- Training hyper-parameters ----
SEED = 42
BATCH_SIZE = 32
VAL_SPLIT = 0.15           # carved out of the training folder
EPOCHS_HEAD = 8            # phase 1: train only the new dense (ANN) head
EPOCHS_FINE = 6            # phase 2: fine-tune top layers of the CNN base
LR_HEAD = 1e-3
LR_FINE = 1e-5
FINE_TUNE_AT = 100         # unfreeze MobileNetV2 layers from this index on
DROPOUT = 0.3
DENSE_UNITS = 256
