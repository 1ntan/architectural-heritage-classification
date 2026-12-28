import sys
from pathlib import Path

# Tambahkan root project ke Python path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import csv
import json

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

from utils.model_loader import load_model, load_class_names
from utils.preprocessing import preprocess_image

# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    BASE_DIR
    / "architecturalheritageelementsdataset128creativecommons"
    / "Architectural_Heritage_Elements_Dataset_128(creative_commons)"
)

SPLIT_DIR = BASE_DIR / "splits"
OUTPUT_DIR = BASE_DIR / "models" / "ood"

MODEL_NAMES = ["EfficientNetB0", "ResNet50"]

BATCH_SIZE = 32
THRESHOLD_PERCENTILE = 99


# =========================================================
# DATA LOADING
# =========================================================

def load_split(split_name, class_names):
    csv_path = SPLIT_DIR / f"{split_name}_split.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV tidak ditemukan: {csv_path}")

    records = []
    missing = 0

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            class_name = row["class_name"]

            if class_name not in class_names:
                continue

            image_path = (
                DATASET_DIR
                / class_name
                / Path(row["filepath"]).name
            )

            if not image_path.is_file():
                missing += 1
                continue

            records.append({
                "path": image_path,
                "class_name": class_name,
                "label": int(row["label"])
            })

    print(
        f"{split_name}: {len(records)} gambar tersedia "
        f"({missing} dilewati)"
    )

    return records


# =========================================================
# FEATURE EXTRACTION
# =========================================================

def extract_embeddings(records, feature_model, model_name):
    all_embeddings = []
    all_labels = []

    for start in range(0, len(records), BATCH_SIZE):
        batch_records = records[start:start + BATCH_SIZE]
        batch_images = []
        batch_labels = []

        for record in batch_records:
            try:
                with Image.open(record["path"]) as image:
                    image = ImageOps.exif_transpose(image).convert("RGB")
                    processed = preprocess_image(image, model_name)
                    batch_images.append(processed[0])
                    batch_labels.append(record["label"])

            except Exception as error:
                print(f"Gagal membaca {record['path'].name}: {error}")

        if not batch_images:
            continue

        batch_array = np.asarray(batch_images, dtype=np.float32)

        embeddings = feature_model.predict(
            batch_array,
            verbose=0
        )

        all_embeddings.append(embeddings)
        all_labels.extend(batch_labels)

        completed = min(start + len(batch_records), len(records))
        print(
            f"\rEkstraksi fitur: {completed}/{len(records)}",
            end=""
        )

    print()

    if not all_embeddings:
        raise RuntimeError("Tidak ada embedding yang berhasil diekstrak.")

    embeddings = np.concatenate(all_embeddings, axis=0)
    labels = np.asarray(all_labels, dtype=np.int32)

    # Normalize embedding untuk cosine distance.
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.maximum(norms, 1e-12)

    return embeddings, labels


# =========================================================
# OOD CALIBRATION
# =========================================================

def calibrate_model(model_name, train_records, val_records, class_names):
    print(f"\n{'=' * 60}")
    print(f"CALIBRATION: {model_name}")
    print(f"{'=' * 60}")

    model = load_model(model_name)

    feature_layer = model.get_layer("global_average_pooling2d")

    feature_model = tf.keras.Model(
        inputs=model.input,
        outputs=feature_layer.output
    )

    print("\nMengambil embedding train...")
    train_embeddings, train_labels = extract_embeddings(
        train_records,
        feature_model,
        model_name
    )

    print("\nMengambil embedding validation...")
    val_embeddings, val_labels = extract_embeddings(
        val_records,
        feature_model,
        model_name
    )

    references = {}
    thresholds = {}
    calibration_counts = {}

    print("\nMenghitung threshold setiap kelas...")

    for class_index, class_name in enumerate(class_names):
        class_train = train_embeddings[
            train_labels == class_index
        ]

        class_val = val_embeddings[
            val_labels == class_index
        ]

        if len(class_train) == 0 or len(class_val) == 0:
            raise RuntimeError(
                f"Referensi train atau validation kosong: {class_name}"
            )

        # Simpan seluruh embedding train kelas tersebut.
        references[f"class_{class_index}"] = class_train.astype(
            np.float32
        )

        # Cosine distance ke tetangga terdekat pada kelas sebenarnya.
        similarities = class_val @ class_train.T
        nearest_similarity = np.max(similarities, axis=1)

        distances = 1.0 - nearest_similarity

        threshold = float(
            np.percentile(distances, THRESHOLD_PERCENTILE)
        )

        thresholds[class_name] = threshold
        calibration_counts[class_name] = {
            "train": int(len(class_train)),
            "validation": int(len(class_val))
        }

        print(
            f"{class_name:20s} "
            f"train={len(class_train):4d} "
            f"validation={len(class_val):4d} "
            f"threshold={threshold:.6f}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model_key = model_name.lower()

    np.savez_compressed(
        OUTPUT_DIR / f"{model_key}_references.npz",
        **references
    )

    metadata = {
        "model_name": model_name,
        "feature_layer": "global_average_pooling2d",
        "distance_metric": "cosine_distance",
        "threshold_percentile": THRESHOLD_PERCENTILE,
        "thresholds": thresholds,
        "counts": calibration_counts,
        "class_names": class_names
    }

    with open(
        OUTPUT_DIR / f"{model_key}_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)

    print(f"\nHasil disimpan di: {OUTPUT_DIR}")
    print(f"Calibration {model_name} selesai.")


# =========================================================
# MAIN
# =========================================================

def main():
    class_names = load_class_names()

    train_records = load_split("train", class_names)
    val_records = load_split("validation", class_names)

    if not train_records or not val_records:
        raise RuntimeError("Data train atau validation kosong.")

    for model_name in MODEL_NAMES:
        calibrate_model(
            model_name,
            train_records,
            val_records,
            class_names
        )

    print("\nOOD CALIBRATION SELESAI UNTUK KEDUA MODEL.")


if __name__ == "__main__":
    main()
