
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support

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

# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent
EVALUATION_DIR = BASE_DIR / "evaluation"

MODEL_CONFIG = {
    "EfficientNetB0": "efficientnetb0",
    "ResNet50": "resnet50",
}

PLOT_TEMPLATE = "plotly_white"

COLORS = {
    "EfficientNetB0": "#A96F4D",
    "ResNet50": "#78896F",
}


# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data
def load_metrics(model_folder):
    path = EVALUATION_DIR / model_folder / "metrics.json"

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_predictions(model_folder):
    path = EVALUATION_DIR / model_folder / "test_predictions.csv"

    if not path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {path}")

    df = pd.read_csv(path)

    required_columns = {
        "label",
        "class_name",
        "predicted_label",
        "predicted_class",
        "confidence",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Kolom berikut tidak tersedia: {', '.join(missing)}"
        )

    return df


# =====================================================
# PREPARE CLASSIFICATION REPORT
# =====================================================

def get_classification_report(df):
    class_mapping = (
        df[["label", "class_name"]]
        .drop_duplicates()
        .sort_values("label")
    )

    labels = class_mapping["label"].tolist()
    class_names = class_mapping["class_name"].tolist()

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            df["label"],
            df["predicted_label"],
            labels=labels,
            zero_division=0,
        )
    )

    report_df = pd.DataFrame({
        "Class": class_names,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "Support": support,
    })

    return report_df


# =====================================================
# PAGE HEADER
# =====================================================

st.markdown(
    """
    <div class="hero-section">
        <div class="hero-eyebrow">
            DEEP LEARNING · MODEL EVALUATION
        </div>
        <h1 class="main-title">Model Evaluation</h1>
        <p class="subtitle">
            Evaluate and compare the performance of
            EfficientNetB0 and ResNet50.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# =====================================================
# LOAD BOTH MODELS
# =====================================================

try:
    model_data = {}

    for model_name, folder in MODEL_CONFIG.items():
        model_data[model_name] = {
            "metrics": load_metrics(folder),
            "predictions": load_predictions(folder),
        }

except Exception as error:
    st.error(f"Unable to load evaluation data: {error}")
    st.stop()


# =====================================================
# PERFORMANCE COMPARISON
# =====================================================

st.subheader("Performance Comparison")

comparison_rows = []

metric_definitions = [
    ("Accuracy", "accuracy"),
    ("Precision", "precision_macro"),
    ("Recall", "recall_macro"),
    ("F1-Score", "f1_macro"),
]

for model_name, data in model_data.items():
    row = {"Model": model_name}

    for label, key in metric_definitions:
        row[label] = data["metrics"].get(key, 0)

    comparison_rows.append(row)

comparison_df = pd.DataFrame(comparison_rows)

comparison_long = comparison_df.melt(
    id_vars="Model",
    var_name="Metric",
    value_name="Score",
)

fig_comparison = px.bar(
    comparison_long,
    x="Metric",
    y="Score",
    color="Model",
    barmode="group",
    color_discrete_map=COLORS,
    text_auto=".3f",
    template=PLOT_TEMPLATE,
    title="Performance Comparison Between Models",
)

fig_comparison.update_traces(
    textposition="outside",
    hovertemplate=(
        "<b>%{fullData.name}</b><br>"
        "Metric: %{x}<br>"
        "Score: %{y:.4f}<extra></extra>"
    ),
)

fig_comparison.update_layout(
    yaxis_title="Score",
    xaxis_title="Evaluation Metric",
    yaxis_range=[0, 1.12],
    legend_title="Model",
    height=500,
)

st.plotly_chart(
    fig_comparison,
    use_container_width=True,
)


# =====================================================
# METRIC SUMMARY
# =====================================================

st.subheader("Evaluation Summary")

for model_name, data in model_data.items():
    metrics = data["metrics"]

    with st.expander(f"{model_name} Evaluation", expanded=False):
        columns = st.columns(4)

        summary_metrics = [
            ("Accuracy", "accuracy"),
            ("Macro Precision", "precision_macro"),
            ("Macro Recall", "recall_macro"),
            ("Macro F1-Score", "f1_macro"),
        ]

        for column, (label, key) in zip(columns, summary_metrics):
            value = metrics.get(key)

            column.metric(
                label,
                f"{value:.4f}" if value is not None else "N/A",
            )

        st.caption(
            f"Test samples: {metrics.get('test_samples', 'N/A'):,}"
        )


st.divider()


# =====================================================
# MODEL EVALUATION DETAILS
# =====================================================

st.subheader("Model Evaluation Details")

selected_model = st.selectbox(
    "Select Model for Detailed Evaluation",
    list(MODEL_CONFIG.keys()),
)

selected_data = model_data[selected_model]
predictions = selected_data["predictions"]

# Keep class ordering consistent.
class_mapping = (
    predictions[["label", "class_name"]]
    .drop_duplicates()
    .sort_values("label")
)

class_names = class_mapping["class_name"].tolist()
class_labels = class_mapping["label"].tolist()


# =====================================================
# CONFUSION MATRIX
# =====================================================

st.subheader("Confusion Matrix")

cm = confusion_matrix(
    predictions["label"],
    predictions["predicted_label"],
    labels=class_labels,
)

fig_cm = go.Figure(
    data=go.Heatmap(
        z=cm,
        x=class_names,
        y=class_names,
        colorscale=[
            [0, "#FFF9ED"],
            [0.5, "#DDA66F"],
            [1, "#813D1C"],
        ],
        text=cm,
        texttemplate="%{text}",
        textfont={"size": 11},
        colorbar={"title": "Count"},
        hovertemplate=(
            "Actual: %{y}<br>"
            "Predicted: %{x}<br>"
            "Number of samples: %{z}"
            "<extra></extra>"
        ),
    )
)

fig_cm.update_layout(
    title=f"Confusion Matrix - {selected_model}",
    xaxis_title="Predicted Label",
    yaxis_title="Actual Label",
    template=PLOT_TEMPLATE,
    height=650,
    xaxis={"tickangle": -40},
    yaxis={"autorange": "reversed"},
)

st.plotly_chart(
    fig_cm,
    use_container_width=True,
)


# =====================================================
# CLASSIFICATION REPORT
# =====================================================

st.subheader("Classification Report")

report_df = get_classification_report(predictions)

st.dataframe(
    report_df.style.format({
        "Precision": "{:.4f}",
        "Recall": "{:.4f}",
        "F1-Score": "{:.4f}",
    }),
    use_container_width=True,
    hide_index=True,
)

report_long = report_df.melt(
    id_vars="Class",
    value_vars=["Precision", "Recall", "F1-Score"],
    var_name="Metric",
    value_name="Score",
)

fig_report = px.bar(
    report_long,
    x="Class",
    y="Score",
    color="Metric",
    barmode="group",
    color_discrete_map={
        "Precision": "#A96F4D",
        "Recall": "#78896F",
        "F1-Score": "#D9B985",
    },
    template=PLOT_TEMPLATE,
    title=f"Classification Report - {selected_model}",
)

fig_report.update_traces(
    hovertemplate=(
        "Class: %{x}<br>"
        "Metric: %{fullData.name}<br>"
        "Score: %{y:.4f}<extra></extra>"
    )
)

fig_report.update_layout(
    xaxis_title="Architectural Heritage Classes",
    yaxis_title="Score",
    yaxis_range=[0, 1.1],
    xaxis={"tickangle": -40},
    height=550,
)

st.plotly_chart(
    fig_report,
    use_container_width=True,
)


st.divider()

# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "HeritageVision | Architectural Heritage Elements Classification"
)
