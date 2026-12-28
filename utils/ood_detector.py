
import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf

from utils.model_loader import BASE_DIR
from utils.preprocessing import preprocess_image


OOD_DIR = BASE_DIR / "models" / "ood"


@st.cache_resource
def load_ood_resources(model_name):
    model_key = model_name.lower()

    reference_path = OOD_DIR / f"{model_key}_references.npz"
    metadata_path = OOD_DIR / f"{model_key}_metadata.json"

    if not reference_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            f"File OOD untuk {model_name} belum tersedia."
        )

    references_file = np.load(reference_path)

    references = {
        key: references_file[key]
        for key in references_file.files
    }

    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    return references, metadata


@st.cache_resource
def load_feature_model(model_name):
    from utils.model_loader import load_model

    model = load_model(model_name)
    feature_layer = model.get_layer("global_average_pooling2d")

    return tf.keras.Model(
        inputs=model.input,
        outputs=feature_layer.output
    )


def check_ood(image, model_name, predicted_class):
    references, metadata = load_ood_resources(model_name)
    feature_model = load_feature_model(model_name)

    class_names = metadata["class_names"]

    if predicted_class not in class_names:
        raise ValueError(f"Kelas tidak dikenal: {predicted_class}")

    class_index = class_names.index(predicted_class)
    reference_key = f"class_{class_index}"

    if reference_key not in references:
        raise ValueError(f"Referensi kelas tidak tersedia: {predicted_class}")

    processed_image = preprocess_image(image, model_name)

    embedding = feature_model.predict(
        processed_image,
        verbose=0
    )[0]

    embedding_norm = np.linalg.norm(embedding)
    embedding = embedding / max(float(embedding_norm), 1e-12)

    class_references = references[reference_key]

    similarities = class_references @ embedding
    nearest_similarity = float(np.max(similarities))

    distance = 1.0 - nearest_similarity
    threshold = float(metadata["thresholds"][predicted_class])

    accepted = distance <= threshold

    return {
        "accepted": accepted,
        "predicted_class": predicted_class,
        "distance": distance,
        "threshold": threshold,
        "nearest_similarity": nearest_similarity,
        "status": "IN-DISTRIBUTION" if accepted else "OUT-OF-DISTRIBUTION"
    }
