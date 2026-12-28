
import numpy as np
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import Image

from utils.model_loader import load_model, load_class_names
from utils.preprocessing import preprocess_image


# =====================================================
# PAGE HEADER
# =====================================================

st.title("Explainable AI - Grad-CAM")
st.caption(
    "Visualize the image regions that influence "
    "the model's classification predictions."
)

st.divider()


# =====================================================
# MODEL CONFIGURATION
# =====================================================

MODEL_BACKBONES = {
    "EfficientNetB0": {
        "backbone": "efficientnetb0",
        "last_conv": "top_conv",
    },
    "ResNet50": {
        "backbone": "resnet50",
        "last_conv": "conv5_block3_3_conv",
    },
}


# =====================================================
# GRAD-CAM FUNCTION
# =====================================================

def generate_gradcam(
    image_array,
    model,
    model_name,
    class_index
):
    """
    Generate Grad-CAM using the nested backbone model
    and the classification head.
    """

    config = MODEL_BACKBONES[model_name]

    # Get nested backbone
    backbone = model.get_layer(config["backbone"])

    # Get final convolutional layer
    last_conv_layer = backbone.get_layer(
        config["last_conv"]
    )

    # Build a model that returns convolutional
    # activations and backbone feature maps.
    grad_backbone = tf.keras.Model(
        inputs=backbone.inputs,
        outputs=[
            last_conv_layer.output,
            backbone.output
        ]
    )

    with tf.GradientTape() as tape:

        conv_outputs, backbone_features = grad_backbone(
            image_array,
            training=False
        )

        # Pass backbone output through the original
        # classification head.
        pooled_features = model.get_layer(
            "global_average_pooling2d"
        )(backbone_features)

        dropout_features = model.get_layer(
            "dropout"
        )(pooled_features, training=False)

        predictions = model.get_layer(
            "predictions"
        )(dropout_features)

        class_score = predictions[:, class_index]

    # Calculate gradients
    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:
        raise ValueError(
            "Unable to calculate gradients for Grad-CAM."
        )

    # Global average pooling of gradients
    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    # Remove batch dimension
    conv_outputs = conv_outputs[0]

    # Weighted combination of feature maps
    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    # ReLU
    heatmap = tf.maximum(heatmap, 0)

    # Normalize heatmap
    max_value = tf.reduce_max(heatmap)

    heatmap = tf.where(
        max_value > 0,
        heatmap / max_value,
        tf.zeros_like(heatmap)
    )

    return heatmap.numpy()


# =====================================================
# CREATE GRAD-CAM OVERLAY
# =====================================================

def create_gradcam_overlay(
    original_image,
    heatmap,
    alpha=0.4
):
    """
    Overlay Grad-CAM heatmap on original image.
    """

    heatmap_image = Image.fromarray(
        np.uint8(heatmap * 255)
    )

    heatmap_image = heatmap_image.resize(
        original_image.size,
        Image.Resampling.BILINEAR
    )

    heatmap_array = np.asarray(
        heatmap_image,
        dtype=np.float32
    ) / 255.0

    colormap = plt.get_cmap("jet")

    colored_heatmap = colormap(
        heatmap_array
    )[:, :, :3]

    colored_heatmap = np.uint8(
        colored_heatmap * 255
    )

    colored_heatmap = Image.fromarray(
        colored_heatmap
    )

    overlay = Image.blend(
        original_image.convert("RGB"),
        colored_heatmap,
        alpha
    )

    return overlay


# =====================================================
# CLASSIFICATION SETTINGS
# =====================================================

st.subheader("Classification Settings")

col1, col2 = st.columns([3, 1])

with col1:
    selected_model = st.selectbox(
        "Select Model",
        ["EfficientNetB0", "ResNet50"]
    )

with col2:
    alpha = st.slider(
        "Heatmap Opacity",
        min_value=0.1,
        max_value=0.8,
        value=0.4,
        step=0.1
    )


# =====================================================
# IMAGE UPLOAD
# =====================================================

st.divider()

st.subheader("Upload Image")

uploaded_file = st.file_uploader(
    "Upload an architectural heritage image",
    type=["jpg", "jpeg", "png"]
)


# =====================================================
# GRAD-CAM PROCESSING
# =====================================================

if uploaded_file is not None:

    original_image = Image.open(
        uploaded_file
    ).convert("RGB")

    st.image(
        original_image,
        caption="Uploaded Image",
        width="stretch"
    )

    if st.button(
        "Generate Grad-CAM",
        type="primary",
        width="stretch"
    ):

        try:

            with st.spinner(
                "Generating Grad-CAM visualization..."
            ):

                # Load model and class names
                model = load_model(selected_model)
                class_names = load_class_names()

                # Preprocess image
                image_array = preprocess_image(
                    original_image,
                    selected_model
                )

                # Predict using the complete model
                predictions = model.predict(
                    image_array,
                    verbose=0
                )[0]

                predicted_index = int(
                    np.argmax(predictions)
                )

                predicted_class = class_names[
                    predicted_index
                ]

                confidence = float(
                    predictions[predicted_index]
                )

                # Generate Grad-CAM
                heatmap = generate_gradcam(
                    image_array=image_array,
                    model=model,
                    model_name=selected_model,
                    class_index=predicted_index
                )

                # Create overlay
                overlay = create_gradcam_overlay(
                    original_image,
                    heatmap,
                    alpha
                )

            # =========================================
            # CLASSIFICATION RESULT
            # =========================================

            st.success(
                "Grad-CAM visualization generated successfully!"
            )

            st.divider()

            st.subheader("Classification Result")

            metric1, metric2 = st.columns(2)

            metric1.metric(
                "Predicted Class",
                predicted_class.replace(
                    "_", " "
                ).title()
            )

            metric2.metric(
                "Confidence",
                f"{confidence * 100:.2f}%"
            )

            # =========================================
            # GRAD-CAM VISUALIZATION
            # =========================================

            st.divider()

            st.subheader("Grad-CAM Visualization")

            col1, col2 = st.columns(2)

            with col1:
                st.image(
                    original_image,
                    caption="Original Image",
                    width="stretch"
                )

            with col2:
                st.image(
                    overlay,
                    caption="Grad-CAM Overlay",
                    width="stretch"
                )

            st.caption(
                "Red and yellow regions indicate stronger "
                "Grad-CAM activation, while blue regions "
                "indicate weaker activation."
            )

            # =========================================
            # ACTIVATION HEATMAP
            # =========================================

            st.divider()

            st.subheader("Activation Heatmap")

            fig, ax = plt.subplots(figsize=(8, 6))

            ax.imshow(
                heatmap,
                cmap="jet"
            )

            ax.axis("off")

            st.pyplot(
                fig,
                width="stretch"
            )

            plt.close(fig)

        except Exception as error:

            st.error(
                f"Grad-CAM generation failed: {error}"
            )

else:

    st.info(
        "Upload an image to start Grad-CAM visualization."
    )
