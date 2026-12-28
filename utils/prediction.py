
import time
import numpy as np

from utils.preprocessing import preprocess_image


def predict_image(image, model, model_name, class_names, top_k=3):
    """
    Predict architectural heritage elements from an image.

    Returns:
        Dictionary containing predicted class, confidence,
        top-k predictions, and inference time.
    """

    # Preprocess image according to model architecture
    processed_image = preprocess_image(image, model_name)

    # Run inference
    start_time = time.perf_counter()
    predictions = model.predict(processed_image, verbose=0)
    inference_time = time.perf_counter() - start_time

    # Convert output to 1D array
    probabilities = np.asarray(predictions[0])

    # Validate output
    if len(probabilities) != len(class_names):
        raise ValueError(
            "Model output does not match the number of classes."
        )

    # Get Top-K predictions
    top_indices = np.argsort(probabilities)[::-1][:top_k]

    top_predictions = [
        {
            "class_name": class_names[index],
            "confidence": float(probabilities[index])
        }
        for index in top_indices
    ]

    # Best prediction
    best_prediction = top_predictions[0]

    return {
        "model_name": model_name,
        "predicted_class": best_prediction["class_name"],
        "confidence": best_prediction["confidence"],
        "top_predictions": top_predictions,
        "inference_time": inference_time
    }
