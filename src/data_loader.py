"""
Module 3b - Dataset loading.

Builds tf.data pipelines for train / validation / test from the
folder-per-class layout. Validation is a stratification-free random split of
the training folder; the test folder is never touched during training.
"""
import tensorflow as tf

from config import BATCH_SIZE, IMG_SIZE, SEED, TEST_DIR, TRAIN_DIR, VAL_SPLIT

AUTOTUNE = tf.data.AUTOTUNE


def load_datasets():
    common = dict(image_size=IMG_SIZE, batch_size=BATCH_SIZE,
                  label_mode="categorical", seed=SEED)  # one-hot labels
    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR, validation_split=VAL_SPLIT, subset="training",
        shuffle=True, **common)
    val_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR, validation_split=VAL_SPLIT, subset="validation",
        shuffle=True, **common)
    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR, shuffle=False, **common)
    class_names = train_ds.class_names
    assert class_names == test_ds.class_names, "train/test class mismatch"

    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds = val_ds.cache().prefetch(AUTOTUNE)
    test_ds = test_ds.cache().prefetch(AUTOTUNE)
    return train_ds, val_ds, test_ds, class_names
