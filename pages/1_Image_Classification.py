
import streamlit as st
import pandas as pd
from PIL import Image, ImageOps
from pathlib import Path

from utils.model_loader import load_model, load_class_names
from utils.prediction import predict_image
from utils.ood_detector import check_ood


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Image Classification | HeritageVision",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# LOAD GLOBAL CSS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent
STYLES_DIR = BASE_DIR / "assets" / "styles"


def load_css(file_path):
    if file_path.exists():
        with open(file_path, "r", encoding="utf-8") as file:
            st.markdown(
                f"<style>{file.read()}</style>",
                unsafe_allow_html=True
            )


load_css(STYLES_DIR / "main.css")
load_css(STYLES_DIR / "components.css")

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.1rem !important;
        }
    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# PAGE HEADER
# =========================================================

st.markdown(
    """
    <div class="hero-section">
        <div class="hero-eyebrow">
            COMPUTER VISION · IMAGE ANALYSIS
        </div>
        <h1 class="main-title">Image Classification</h1>
        <p class="subtitle">
            Identify architectural heritage elements using deep learning.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <style>
        div[data-testid="stMainBlockContainer"] {
            padding-top: 0.8rem !important;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# =========================================================
# LOAD CLASS NAMES
# =========================================================

try:
    class_names = load_class_names()
except Exception as e:
    st.error(f"Failed to load class names: {e}")
    st.stop()


# =========================================================
# MODEL CONFIGURATION
# =========================================================

col1, col2, col3 = st.columns([1.2, 1, 1])

with col1:
    model_option = st.selectbox(
        "Select Model",
        [
            "EfficientNetB0",
            "ResNet50",
            "Compare Both Models"
        ]
    )

with col2:
    output_option = st.selectbox(
        "Prediction Output",
        ["Top 3 Predictions", "Top 5 Predictions"]
    )

with col3:
    threshold = st.slider(
        "Confidence Threshold",
        min_value=0.30,
        max_value=0.95,
        value=0.60,
        step=0.05,
        format="%.2f"
    )

top_k = 3 if output_option == "Top 3 Predictions" else 5

st.caption(
    f"Confidence must be at least {threshold:.0%}. "
    "Images must also pass the OOD detection check."
)


# =========================================================
# IMAGE UPLOAD
# =========================================================

st.markdown("## Upload Image")

uploaded_file = st.file_uploader(
    "Choose an architectural heritage image",
    type=["jpg", "jpeg", "png"],
    help="Supported formats: JPG, JPEG, PNG."
)


# =========================================================
# PREDICTION DISPLAY FUNCTION
# =========================================================

def display_model_result(result, threshold, output_option):

    confidence_passed = result["confidence"] >= threshold
    ood_passed = result["ood"]["accepted"]

    accepted = confidence_passed and ood_passed

    st.markdown(f"### {result['model_name']}")

    if accepted:
        st.success("Image Accepted")

        st.caption("Predicted Class")

        st.markdown(
            f"## {result['predicted_class'].replace('_', ' ').title()}"
        )

    else:
        st.error("Prediction Rejected")

        if not ood_passed:
            st.warning(
                "Out-of-Distribution detected. "
                "The image does not sufficiently match the known "
                "class feature references."
            )

        if not confidence_passed:
            st.warning(
                "The model confidence is below the selected threshold."
            )

    st.metric(
        "Confidence",
        f"{result['confidence'] * 100:.2f}%"
    )

    st.metric(
        "Inference Time",
        f"{result['inference_time']:.4f} sec"
    )

    st.markdown("#### OOD Detection")

    ood_col1, ood_col2 = st.columns(2)

    with ood_col1:
        st.metric(
            "Feature Distance",
            f"{result['ood']['distance']:.4f}"
        )

    with ood_col2:
        st.metric(
            "OOD Threshold",
            f"{result['ood']['threshold']:.4f}"
        )

    if ood_passed:
        st.success("In-Distribution: Feature distance is within threshold.")
    else:
        st.error("Out-of-Distribution: Feature distance exceeds threshold.")

    if accepted:
        st.markdown(f"#### {output_option}")

        for rank, prediction in enumerate(
            result["top_predictions"],
            start=1
        ):
            class_name = (
                prediction["class_name"]
                .replace("_", " ")
                .title()
            )

            confidence = prediction["confidence"] * 100

            st.write(
                f"**{rank}. {class_name}** — {confidence:.2f}%"
            )

            st.progress(float(prediction["confidence"]))


# =========================================================
# PROCESS UPLOADED IMAGE
# =========================================================

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image).convert("RGB")
        image_col, info_col = st.columns([1, 1])

        with image_col:
            st.image(
                image,
                caption="Uploaded Image",
                use_container_width=True
            )

        with info_col:
            st.markdown("### Image Information")

            st.write(f"**File name:** {uploaded_file.name}")
            st.write(f"**Image size:** {image.width} × {image.height}")
            st.write("**Format:** RGB")
            st.write(f"**Available classes:** {len(class_names)}")

        # =================================================
        # RUN CLASSIFICATION
        # =================================================

        if st.button(
            "Run Classification",
            type="primary",
            use_container_width=True
        ):

            selected_models = (
                ["EfficientNetB0", "ResNet50"]
                if model_option == "Compare Both Models"
                else [model_option]
            )

            results = []

            progress = st.progress(0)
            status = st.empty()

            try:
                for index, model_name in enumerate(selected_models):

                    status.info(f"Running {model_name}...")

                    model = load_model(model_name)

                    result = predict_image(
                        image=image,
                        model=model,
                        model_name=model_name,
                        class_names=class_names,
                        top_k=top_k
                    )

                    # =====================================
                    # OOD DETECTION
                    # =====================================

                    ood_result = check_ood(
                        image=image,
                        model_name=model_name,
                        predicted_class=result["predicted_class"]
                    )

                    result["ood"] = ood_result

                    result["confidence_passed"] = (
                        result["confidence"] >= threshold
                    )

                    result["accepted"] = (
                        result["confidence_passed"]
                        and ood_result["accepted"]
                    )

                    results.append(result)

                    progress.progress(
                        (index + 1) / len(selected_models)
                    )

                status.success("Prediction process completed.")

                # =============================================
                # CLASSIFICATION VALIDATION
                # =============================================

                st.markdown("## Classification Validation")

                if len(results) == 1:
                    accepted = results[0]["accepted"]

                else:
                    confidence_passed = all(
                        result["confidence_passed"]
                        for result in results
                    )

                    ood_passed = all(
                        result["ood"]["accepted"]
                        for result in results
                    )

                    predictions_agree = (
                        results[0]["predicted_class"]
                        == results[1]["predicted_class"]
                    )

                    accepted = (
                        confidence_passed
                        and ood_passed
                        and predictions_agree
                    )

                if accepted:
                    st.success(
                        "Image accepted. Both confidence and OOD "
                        "validation criteria are satisfied."
                    )

                else:
                    st.error(
                        "Image rejected or uncertain. "
                        "The prediction does not meet all validation criteria."
                    )

                    if len(results) == 2:

                        if not confidence_passed:
                            st.warning(
                                "At least one model produced confidence "
                                "below the selected threshold."
                            )

                        if not ood_passed:
                            st.warning(
                                "At least one model detected the image "
                                "as Out-of-Distribution."
                            )

                        if not predictions_agree:
                            st.warning(
                                "The two models predicted different classes. "
                                "The image is marked as uncertain."
                            )

                # =============================================
                # CLASSIFICATION RESULTS
                # =============================================

                st.markdown("## Classification Results")

                result_columns = st.columns(len(results))

                for index, result in enumerate(results):
                    with result_columns[index]:
                        display_model_result(
                            result,
                            threshold,
                            output_option
                        )

                # =============================================
                # MODEL COMPARISON
                # =============================================

                if len(results) == 2:

                    st.markdown("## Model Comparison")

                    comparison_data = []

                    for result in results:

                        comparison_data.append({
                            "Model": result["model_name"],

                            "Predicted Class": (
                                result["predicted_class"]
                                if result["accepted"]
                                else "Rejected"
                            ),

                            "Confidence (%)": round(
                                result["confidence"] * 100, 2
                            ),

                            "OOD Distance": round(
                                result["ood"]["distance"], 4
                            ),

                            "OOD Threshold": round(
                                result["ood"]["threshold"], 4
                            ),

                            "Inference Time (sec)": round(
                                result["inference_time"], 4
                            ),

                            "OOD Status": (
                                "In-Distribution"
                                if result["ood"]["accepted"]
                                else "Out-of-Distribution"
                            ),

                            "Status": (
                                "Accepted"
                                if result["accepted"]
                                else "Rejected"
                            )
                        })

                    comparison_df = pd.DataFrame(comparison_data)

                    st.dataframe(
                        comparison_df,
                        use_container_width=True,
                        hide_index=True
                    )

            except Exception as e:
                status.empty()
                st.error(f"Classification failed: {e}")

    except Exception as e:
        st.error(f"Unable to process uploaded image: {e}")

else:
    st.info(
        "Upload an image to start architectural heritage classification."
    )


# =========================================================
# SUPPORTED ARCHITECTURAL CLASSES
# =========================================================

with st.expander("View Supported Architectural Classes"):

    class_columns = st.columns(2)

    for index, class_name in enumerate(class_names):

        with class_columns[index % 2]:
            st.write(
                f"{index + 1}. "
                f"{class_name.replace('_', ' ').title()}"
            )
