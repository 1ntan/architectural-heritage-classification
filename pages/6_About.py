
import streamlit as st

st.set_page_config(
    page_title="About | HeritageVision",
    page_icon="🏛️",
    layout="wide"
)

# =========================
# HEADER
# =========================
st.title("🏛️ About HeritageVision")

st.markdown(
    """
    **Image Classification of Architectural Heritage Elements**

    HeritageVision is a deep learning application developed to
    automatically identify and classify architectural heritage
    elements from digital images.
    """
)

st.divider()

# =========================
# PROJECT OVERVIEW
# =========================
st.subheader("Project Overview")

st.markdown(
    """
    This project applies **Deep Learning** and **Transfer Learning**
    to classify architectural heritage elements into 10 different
    categories.

    Two pretrained convolutional neural network models are
    implemented and evaluated:
    - **EfficientNetB0**
    - **ResNet50**

    Both models are fine-tuned to recognize architectural
    characteristics and patterns in heritage images.
    """
)

# =========================
# DATASET INFORMATION
# =========================
st.divider()
st.subheader("Dataset Information")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Images", "10,235")

with col2:
    st.metric("Classification Classes", "10")

with col3:
    st.metric("Input Resolution", "224 × 224")

st.caption(
    "Dataset: Architectural Heritage Elements Dataset"
)

# =========================
# MODEL INFORMATION
# =========================
st.divider()
st.subheader("Deep Learning Models")

col1, col2 = st.columns(2)

with col1:
    st.markdown("#### EfficientNetB0")
    st.markdown(
        """
        A convolutional neural network architecture designed
        to achieve computational efficiency while maintaining
        strong image classification performance.
        """
    )

with col2:
    st.markdown("#### ResNet50")
    st.markdown(
        """
        A deep residual network that uses shortcut connections
        to support the training of deeper neural networks
        and learn complex image features.
        """
    )

# =========================
# CLASSIFICATION CATEGORIES
# =========================
st.divider()
st.subheader("Classification Categories")

classes = [
    "Altar",
    "Apse",
    "Bell Tower",
    "Column",
    "Dome (Inner)",
    "Dome (Outer)",
    "Flying Buttress",
    "Gargoyle",
    "Stained Glass",
    "Vault"
]

col1, col2 = st.columns(2)

for index, class_name in enumerate(classes):
    target_col = col1 if index < 5 else col2
    with target_col:
        st.markdown(f"{index + 1}. {class_name}")

# =========================
# APPLICATION FEATURES
# =========================
st.divider()
st.subheader("Application Features")

features = [
    ("Image Classification", "Classify a single uploaded image."),
    ("Batch Classification", "Classify multiple images in one process."),
    ("Camera Classification", "Perform classification using a camera input."),
    ("Model Evaluation", "Explore model performance and evaluation metrics."),
    ("Grad-CAM Explainability", "Visualize image regions influencing predictions.")
]

for feature, description in features:
    with st.expander(feature):
        st.write(description)

# =========================
# TECHNOLOGY STACK
# =========================
st.divider()
st.subheader("Technology Stack")

tech_col1, tech_col2 = st.columns(2)

with tech_col1:
    st.markdown(
        """
        **Programming & Deep Learning**
        - Python
        - TensorFlow
        - Keras
        - NumPy
        - Pandas
        """
    )

with tech_col2:
    st.markdown(
        """
        **Application & Visualization**
        - Streamlit
        - Matplotlib
        - Seaborn
        - Scikit-learn
        - Pillow
        """
    )

# =========================
# FOOTER
# =========================
st.divider()

st.markdown(
    """
    <div style="text-align: center; padding: 15px 0;">
        <h3>HeritageVision</h3>
        <p>Deep Learning for Architectural Heritage Image Classification</p>
    </div>
    """,
    unsafe_allow_html=True
)
