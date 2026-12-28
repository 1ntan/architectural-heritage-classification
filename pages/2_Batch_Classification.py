
import streamlit as st
import pandas as pd
from PIL import Image
from io import BytesIO

from utils.model_loader import load_model, load_class_names
from utils.prediction import predict_image
from utils.ood_detector import check_ood


# =====================================================
# PAGE CONFIGURATION
# =====================================================
st.set_page_config(
    page_title="Batch Classification | HeritageVision",
    page_icon="📁",
    layout="wide"
)


# =====================================================
# CUSTOM CSS
# =====================================================
st.markdown("""
<style>
    .image-hero {
        background: linear-gradient(110deg, #F0E5D3, #F6F1E6);
        border: 1px solid #D8CDBB;
        border-left: 5px solid #A66B43;
        border-radius: 14px;
        padding: 12px 24px !important;
        margin-bottom: 8px !important;
    }

    .image-eyebrow {
        color: #405B38;
        font-size: 0.65rem;
        font-weight: 800;
        letter-spacing: 2px;
        margin: 0 0 5px 0 !important;
    }

    .image-hero h1 {
        color: #805638 !important;
        font-size: 2.1rem !important;
        font-weight: 750;
        margin: 0 0 5px 0 !important;
        padding: 0 !important;
    }

    .image-hero p {
        color: #59432F !important;
        font-size: 0.95rem;
        margin: 0 !important;
        padding: 0 !important;
    }

    .result-accepted {
        background: #EAF4EA;
        border: 1px solid #B8D5B8;
        border-radius: 9px;
        padding: 12px 15px;
        color: #285B32;
        font-weight: 650;
        margin-bottom: 12px;
    }

    .result-rejected {
        background: #FCECEC;
        border: 1px solid #E8BDBD;
        border-radius: 9px;
        padding: 12px 15px;
        color: #9B3030;
        font-weight: 650;
        margin-bottom: 12px;
    }

    .result-note {
        background: #FFF7E6;
        border: 1px solid #E8D5A8;
        border-radius: 8px;
        padding: 10px 12px;
        color: #76551E;
        font-size: 0.88rem;
        margin-top: 10px;
    }
    
    /* Reduce page spacing */
    .main .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 1rem !important;
    }

    /* Reduce vertical gaps between Streamlit elements */
    .main [data-testid="stMainBlockContainer"] 
    > [data-testid="stVerticalBlock"] {
        gap: 0.8rem !important;
    }

    /* Compact hero section */
    .image-hero {
        padding: 26px 30px !important;
        margin-bottom: 12px !important;
    }

    /* Reduce heading spacing */
    h2 {
        margin-top: 0.8rem !important;
        margin-bottom: 0.5rem !important;
    }

    /* Compact dividers */
    hr {
        margin-top: 0.8rem !important;
        margin-bottom: 0.8rem !important;
    }
</style>
""", unsafe_allow_html=True)


# =====================================================
# PAGE HEADER
# =====================================================
st.markdown("""
<div class="image-hero">
    <div class="image-eyebrow">
        COMPUTER VISION · IMAGE ANALYSIS
    </div>
    <h1>Batch Classification</h1>
    <p>Classify multiple architectural heritage element images in a single process.</p>
</div>
""", unsafe_allow_html=True)

st.markdown(
    "Upload multiple images to identify architectural heritage categories. "
    "Choose one model or compare predictions from both models."
)


# =====================================================
# LOAD CLASS NAMES
# =====================================================
try:
    class_names = load_class_names()
except Exception as e:
    st.error(f"Failed to load class names: {e}")
    st.stop()


# =====================================================
# SESSION STATE
# =====================================================
if "batch_results" not in st.session_state:
    st.session_state.batch_results = []

if "batch_images" not in st.session_state:
    st.session_state.batch_images = []


# =====================================================
# CLASSIFICATION SETTINGS
# =====================================================
st.subheader("Classification Settings")

col1, col2, col3 = st.columns([1.5, 1.3, 1])

with col1:
    model_option = st.selectbox(
        "Select Model",
        [
            "EfficientNetB0",
            "ResNet50",
            "Compare Both Models"
        ],
        key="batch_model_option"
    )

with col2:
    prediction_option = st.selectbox(
        "Number of Predictions",
        [
            "Top 3 Predictions",
            "Top 5 Predictions"
        ],
        key="batch_prediction_option"
    )

with col3:
    confidence_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.30,
        max_value=0.95,
        value=0.60,
        step=0.05,
        key="batch_confidence_threshold"
    )

top_k = 3 if prediction_option == "Top 3 Predictions" else 5

st.caption(
    f"Minimum confidence threshold: {confidence_threshold:.0%}. "
    "Images must also pass the OOD validation."
)

st.metric("Number of Classes", len(class_names))


# =====================================================
# IMAGE UPLOAD
# =====================================================
st.subheader("Upload Images")

uploaded_files = st.file_uploader(
    "Choose multiple architectural heritage images",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
    help="You can select multiple JPG, JPEG, or PNG images.",
    key="batch_image_uploader"
)


if uploaded_files:

    st.success(f"{len(uploaded_files)} images uploaded successfully.")

    preview_columns = st.columns(4)

    for index, uploaded_file in enumerate(uploaded_files):
        try:
            image = Image.open(
                BytesIO(uploaded_file.getvalue())
            ).convert("RGB")

            with preview_columns[index % 4]:
                st.image(
                    image,
                    caption=uploaded_file.name,
                    use_container_width=True
                )

        except Exception:
            with preview_columns[index % 4]:
                st.error(
                    f"Unable to preview: {uploaded_file.name}"
                )

    # =================================================
    # BATCH CLASSIFICATION PROCESS
    # =================================================
    if st.button(
        "Start Batch Classification",
        type="primary",
        use_container_width=True
    ):

        selected_models = (
            ["EfficientNetB0", "ResNet50"]
            if model_option == "Compare Both Models"
            else [model_option]
        )

        total_tasks = len(uploaded_files) * len(selected_models)

        results = []
        image_records = []

        progress = st.progress(0)
        status = st.empty()

        completed_tasks = 0

        try:
            # Load selected models once
            models = {}

            for model_name in selected_models:
                status.info(f"Loading {model_name}...")
                models[model_name] = load_model(model_name)

            # Process each uploaded image
            for file_index, uploaded_file in enumerate(uploaded_files):

                image_bytes = uploaded_file.getvalue()

                image = Image.open(
                    BytesIO(image_bytes)
                ).convert("RGB")

                file_name = uploaded_file.name

                image_records.append({
                    "file_name": file_name,
                    "image_bytes": image_bytes,
                    "image_size": (
                        f"{image.width} × {image.height}"
                    )
                })

                for model_name in selected_models:

                    status.info(
                        f"Processing image {file_index + 1} "
                        f"of {len(uploaded_files)} "
                        f"using {model_name}..."
                    )

                    # ---------------------------------
                    # MODEL PREDICTION
                    # ---------------------------------
                    prediction = predict_image(
                        image=image,
                        model=models[model_name],
                        model_name=model_name,
                        class_names=class_names,
                        top_k=top_k
                    )

                    predicted_class = prediction["predicted_class"]
                    confidence = float(prediction["confidence"])

                    # ---------------------------------
                    # CONFIDENCE VALIDATION
                    # ---------------------------------
                    confidence_passed = (
                        confidence >= confidence_threshold
                    )

                    # ---------------------------------
                    # OOD VALIDATION
                    # ---------------------------------
                    ood_result = check_ood(
                        image=image,
                        model_name=model_name,
                        predicted_class=predicted_class
                    )

                    ood_passed = bool(ood_result["accepted"])

                    # ---------------------------------
                    # FINAL DECISION
                    # ---------------------------------
                    accepted = (
                        confidence_passed and ood_passed
                    )

                    decision = "Accepted" if accepted else "Rejected"

                    # Rejection reason
                    if not confidence_passed and not ood_passed:
                        rejection_reason = (
                            "The confidence score is below the minimum "
                            "threshold and the image is outside the "
                            "known data distribution."
                        )

                    elif not confidence_passed:
                        rejection_reason = (
                            "The confidence score does not meet "
                            "the minimum threshold."
                        )

                    elif not ood_passed:
                        rejection_reason = (
                            "The image is outside the supported "
                            "architectural heritage categories."
                        )

                    else:
                        rejection_reason = (
                            "The image passed all validation checks."
                        )

                    # Only show classification results for accepted images
                    accepted_class = (
                        predicted_class.replace("_", " ").title()
                        if accepted else "—"
                    )

                    top_predictions_text = (
                        ", ".join([
                            (
                                f"{item['class_name'].replace('_', ' ').title()} "
                                f"({item['confidence'] * 100:.2f}%)"
                            )
                            for item in prediction["top_predictions"]
                        ])
                        if accepted else "—"
                    )

                    # ---------------------------------
                    # STORE RESULTS
                    # ---------------------------------
                    results.append({
                        "File Name": file_name,
                        "Model": model_name,
                        "Classification Result": accepted_class,
                        "Confidence (%)": (
                            round(confidence * 100, 2)
                            if accepted else None
                        ),
                        "Confidence Status": (
                            "Passed" if confidence_passed else "Failed"
                        ),
                        "Feature Distance": round(
                            float(ood_result["distance"]), 4
                        ),
                        "OOD Threshold": round(
                            float(ood_result["threshold"]), 4
                        ),
                        "OOD Status": (
                            "In-Distribution"
                            if ood_passed
                            else "Out-of-Distribution"
                        ),
                        "Inference Time (seconds)": round(
                            prediction["inference_time"], 4
                        ),
                        "Status": decision,
                        "Rejection Reason": rejection_reason,
                        "Top Predictions": top_predictions_text
                    })

                    completed_tasks += 1

                    progress.progress(
                        completed_tasks / total_tasks
                    )

            # Save results to session state
            st.session_state.batch_results = results
            st.session_state.batch_images = image_records

            status.success(
                f"Batch classification completed! "
                f"{len(uploaded_files)} images processed successfully."
            )

        except Exception as e:
            status.empty()
            st.error(f"Batch classification failed: {e}")


# =====================================================
# DISPLAY CLASSIFICATION RESULTS
# =====================================================
if st.session_state.batch_results:

    st.subheader("Batch Classification Results")

    results_df = pd.DataFrame(
        st.session_state.batch_results
    )

    # -----------------------------------------------
    # SUMMARY METRICS
    # -----------------------------------------------
    total_images = len(st.session_state.batch_images)
    total_predictions = len(results_df)

    accepted_count = (
        results_df["Status"] == "Accepted"
    ).sum()

    rejected_count = (
        results_df["Status"] == "Rejected"
    ).sum()

    accepted_confidences = results_df.loc[
        results_df["Status"] == "Accepted",
        "Confidence (%)"
    ].dropna()

    average_confidence = (
        accepted_confidences.mean()
        if not accepted_confidences.empty
        else None
    )

    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric("Total Images", total_images)
    metric2.metric("Total Predictions", total_predictions)
    metric3.metric("Accepted", int(accepted_count))
    metric4.metric("Rejected", int(rejected_count))

    if average_confidence is not None:
        st.metric(
            "Average Confidence (Accepted Images)",
            f"{average_confidence:.2f}%"
        )
    else:
        st.metric(
            "Average Confidence (Accepted Images)",
            "—"
        )

    # -----------------------------------------------
    # CLASSIFICATION OVERVIEW
    # -----------------------------------------------
    st.markdown("### Classification Overview")

    st.caption(
        "Classification results are displayed only for accepted images. "
        "Rejected images do not show predicted classes."
    )

    overview_columns = [
        "File Name",
        "Model",
        "Classification Result",
        "Confidence (%)",
        "Feature Distance",
        "OOD Threshold",
        "OOD Status",
        "Inference Time (seconds)",
        "Status"
    ]

    display_df = results_df[overview_columns].copy()

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    # -----------------------------------------------
    # INDIVIDUAL IMAGE RESULTS
    # -----------------------------------------------
    st.markdown("### Individual Image Results")

    for image_record in st.session_state.batch_images:

        file_name = image_record["file_name"]

        with st.expander(f"🖼️ {file_name}"):

            image_col, result_col = st.columns([1, 2])

            with image_col:
                st.image(
                    image_record["image_bytes"],
                    caption=file_name,
                    use_container_width=True
                )

                st.caption(
                    f"Image size: {image_record['image_size']}"
                )

            with result_col:

                image_results = results_df[
                    results_df["File Name"] == file_name
                ]

                for _, row in image_results.iterrows():

                    st.markdown(f"#### {row['Model']}")

                    if row["Status"] == "Accepted":

                        st.markdown(
                            '<div class="result-accepted">'
                            '✓ Image Accepted'
                            '</div>',
                            unsafe_allow_html=True
                        )

                        st.write(
                            "Classification Result: "
                            f"**{row['Classification Result']}**"
                        )

                        st.write(
                            "Confidence Score: "
                            f"**{row['Confidence (%)']:.2f}%**"
                        )

                        st.caption(
                            f"{top_k} Top Predictions: "
                            f"{row['Top Predictions']}"
                        )

                        st.caption(
                            "The image meets the confidence threshold "
                            "and passes OOD validation."
                        )

                    else:

                        st.markdown(
                            '<div class="result-rejected">'
                            '✕ Image Rejected'
                            '</div>',
                            unsafe_allow_html=True
                        )

                        st.markdown(
                            f'<div class="result-note">'
                            f'<strong>Rejection reason:</strong> '
                            f'{row["Rejection Reason"]}'
                            f'</div>',
                            unsafe_allow_html=True
                        )

                    st.caption(
                        "Inference Time: "
                        f"{row['Inference Time (seconds)']:.2f} seconds"
                    )

    # -----------------------------------------------
    # EXPORT RESULTS
    # -----------------------------------------------
    st.subheader("Export Results")

    csv_data = results_df.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="Download Results as CSV",
        data=csv_data,
        file_name="heritagevision_batch_classification_results.csv",
        mime="text/csv",
        type="primary",
        use_container_width=True
    )

    if st.button(
        "Clear Classification Results",
        use_container_width=True
    ):
        st.session_state.batch_results = []
        st.session_state.batch_images = []
        st.rerun()

else:
    st.info(
        "Upload multiple images to start batch classification."
    )


# =====================================================
# SUPPORTED ARCHITECTURAL CLASSES
# =====================================================
with st.expander("View Supported Architectural Classes"):

    class_columns = st.columns(2)

    for index, class_name in enumerate(class_names):

        with class_columns[index % 2]:
            st.write(
                f"{index + 1}. "
                f"{class_name.replace('_', ' ').title()}"
            )
