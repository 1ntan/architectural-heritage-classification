
import json
from pathlib import Path

import streamlit as st
import tensorflow as tf


# Root directory project
BASE_DIR = Path(__file__).resolve().parent.parent

# Model directory
MODEL_DIR = BASE_DIR / "models"

# Model paths
MODEL_PATHS = {
    "EfficientNetB0": MODEL_DIR / "efficientnetb0_best.keras",
    "ResNet50": MODEL_DIR / "resnet50_best.keras",
}

# Class names path
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"


@st.cache_resource
def load_class_names():
    """Load class names from JSON file."""

    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(
            f"Class names file not found: {CLASS_NAMES_PATH}"
        )

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
        class_names = json.load(file)

    if not isinstance(class_names, list) or not class_names:
        raise ValueError("class_names.json must contain a non-empty list.")

    return class_names


@st.cache_resource
def load_model(model_name: str):
    """Load a trained image classification model."""

    if model_name not in MODEL_PATHS:
        raise ValueError(f"Unknown model: {model_name}")

    model_path = MODEL_PATHS[model_name]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    return model


def load_all_models():
    """Load both trained models."""

    models = {}

    for model_name in MODEL_PATHS:
        models[model_name] = load_model(model_name)

    return models
