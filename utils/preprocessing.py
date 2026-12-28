
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps


IMG_SIZE = (224, 224)


def preprocess_image(image: Image.Image, model_name: str) -> np.ndarray:
    """
    Preprocessing gambar sesuai arsitektur model.
    Mendukung EfficientNetB0 dan ResNet50.
    """

    # Pastikan orientasi dan format gambar benar
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")
    image = image.resize(
        (IMG_SIZE[1], IMG_SIZE[0]),
        Image.Resampling.BILINEAR
    )

    # Konversi ke array float32 dengan rentang 0–255
    image_array = np.asarray(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    # Preprocessing khusus ResNet50
    if model_name.lower() == "resnet50":
        image_array = tf.keras.applications.resnet50.preprocess_input(
            image_array
        )

    elif model_name.lower() == "efficientnetb0":
        # EfficientNetB0 menggunakan rescaling internal
        # sehingga tidak memerlukan preprocess_input tambahan.
        pass

    else:
        raise ValueError(f"Model tidak dikenal: {model_name}")

    return image_array
