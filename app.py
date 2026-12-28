import os
from pathlib import Path
import pandas as pd
import streamlit as st
from textwrap import dedent

# PAGE CONFIGURATION
st.set_page_config(
    page_title="HeritageVision | Architectural Heritage Classification",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="collapsed")

# DIRECTORY CONFIGURATION
BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
STYLES_DIR = ASSETS_DIR / "styles"
SAMPLES_DIR = ASSETS_DIR / "samples"

CLASS_NAMES = [
    "altar",
    "apse",
    "bell_tower",
    "column",
    "dome(inner)",
    "dome(outer)",
    "flying_buttress",
    "gargoyle",
    "stained_glass",
    "vault"]

CLASS_LABELS = {
    "altar": "Altar",
    "apse": "Apse",
    "bell_tower": "Bell Tower",
    "column": "Column",
    "dome(inner)": "Dome (Inner)",
    "dome(outer)": "Dome (Outer)",
    "flying_buttress": "Flying Buttress",
    "gargoyle": "Gargoyle",
    "stained_glass": "Stained Glass",
    "vault": "Vault"}

SAMPLE_FILES = {
    "altar": "altar.jpg",
    "apse": "Apse.jpg",
    "bell_tower": "bell_tower.jpg",
    "column": "column.jpg",
    "dome(inner)": "dome(inner).jpg",
    "dome(outer)": "dome(outer).jpg",
    "flying_buttress": "flying_buttress.jpg",
    "gargoyle": "gargoyle.jpg",
    "stained_glass": "stained_glass.jpg",
    "vault": "vault.jpg"}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# LOAD CSS
def load_css(file_path):
    if file_path.exists():
        with open(file_path, "r", encoding="utf-8") as file:
            st.markdown(
                f"<style>{file.read()}</style>",
                unsafe_allow_html=True)
            
load_css(STYLES_DIR / "main.css")
load_css(STYLES_DIR / "components.css")

# FIND DATASET DIRECTORY
@st.cache_resource
def find_dataset_root():
    excluded = {
        ".venv",
        ".git",
        "__pycache__",
        "assets",
        "evaluation",
        "models",
        "pages",
        "utils",
        "test"}

    for root, directories, files in os.walk(BASE_DIR):
        directories[:] = [
            directory
            for directory in directories
            if directory not in excluded]

        current_path = Path(root)
        if all(
            (current_path / class_name).is_dir()
            for class_name in CLASS_NAMES):
            return current_path
    return None

DATASET_DIR = find_dataset_root()

# DATASET STATISTICS
@st.cache_data
def get_dataset_statistics():
    counts = {}
    if DATASET_DIR is not None:
        for class_name in CLASS_NAMES:
            class_dir = DATASET_DIR / class_name
            image_count = sum(
                1
                for file in class_dir.rglob("*")
                if file.is_file()
                and file.suffix.lower() in IMAGE_EXTENSIONS)
            counts[class_name] = image_count
    else:
        # Original dataset statistics as fallback.
        counts = {
            "altar": 829,
            "apse": 514,
            "bell_tower": 1059,
            "column": 1919,
            "dome(inner)": 616,
            "dome(outer)": 1177,
            "flying_buttress": 407,
            "gargoyle": 1571,
            "stained_glass": 1033,
            "vault": 1110}
    return counts

dataset_counts = get_dataset_statistics()
total_images = sum(dataset_counts.values())

# HERO SECTION
def render_hero():
    st.markdown(
        """
<div class="hero-section">
    <div class="hero-eyebrow">
        DEEP LEARNING · COMPUTER VISION
    </div>
    <h1 class="main-title">HeritageVision</h1>
    <p class="subtitle">
        Deep Learning-Based Classification of Architectural Heritage Elements
    </p>
</div>
        """,
        unsafe_allow_html=True)

def render_featured_intro():
    image_path = (
        Path(__file__).resolve().parent
        / "assets"
        / "samples"
        / "uap.jpg")

    image_col, content_col = st.columns(
        [1.1, 1.4],
        gap="large",
        vertical_alignment="center")

    with image_col:
        if image_path.exists():
            st.image(str(image_path), width="stretch")
        else:
            st.warning("Featured image not found.")

    with content_col:
        featured_html = """
<div class="featured-intro-card">
    <div class="featured-intro-label">ABOUT THE PROJECT</div>

    <h2>Discover Architectural Heritage</h2>

    <p>
        HeritageVision is a deep learning application designed
        to identify and classify architectural heritage
        elements from digital images.
    </p>

    <p>
        The application recognizes ten architectural categories
        using two transfer learning models:
        <strong>EfficientNetB0</strong> and
        <strong>ResNet50</strong>.
    </p>

    <div class="featured-tags">
        <span class="featured-tag">10 Heritage Classes</span>
        <span class="featured-tag">EfficientNetB0</span>
        <span class="featured-tag">ResNet50</span>
    </div>
</div>
"""
        st.html(featured_html)
        
# DATASET OVERVIEW
def render_dataset_overview():
    st.markdown("## Dataset at a Glance")
    st.markdown(
        """
        <p class="section-description">
            An overview of the architectural heritage image dataset
            used to develop and evaluate the classification models.
        </p>
        """,
        unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(
            label="Total Images",
            value=f"{total_images:,}")
    with col2:
        st.metric(
            label="Classification Classes",
            value=len(CLASS_NAMES))
    with col3:
        st.metric(
            label="Input Resolution",
            value="224 × 224")
    if DATASET_DIR is None:
        st.warning(
            "Dataset folder was not detected automatically. "
            "The displayed class counts use the original dataset statistics.")

# ARCHITECTURAL HERITAGE CLASSES
def render_class_gallery():
    st.markdown("## Architectural Heritage Classes")
    st.markdown(
        """
        <p class="section-description">
            Explore the ten architectural heritage categories
            recognized by HeritageVision.
        </p>
        """,
        unsafe_allow_html=True)
    columns = st.columns(5, gap="medium")

    for index, class_name in enumerate(CLASS_NAMES):
        sample_path = SAMPLES_DIR / SAMPLE_FILES[class_name]
        with columns[index % 5]:
            with st.container(
                border=True,
                key=f"class_card_{index}"):
                if sample_path.exists():
                    st.image(
                        str(sample_path),
                        width="stretch")
                else:
                    st.warning(f"Sample image unavailable: {SAMPLE_FILES[class_name]}")

                st.markdown(
                    f"""
                    <div class="class-card-info">
                        <div class="class-card-name">
                            {CLASS_LABELS[class_name]}
                        </div>
                        <div class="class-card-count">
                            {dataset_counts[class_name]:,} images
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True)

# DATASET DISTRIBUTION
def render_dataset_distribution():
    st.markdown("## Dataset Distribution")
    st.markdown(
        """
        <p class="section-description">
            Distribution of images across the ten architectural
            heritage categories.
        </p>
        """,
        unsafe_allow_html=True)

    distribution_df = pd.DataFrame({
        "Class": [
            CLASS_LABELS[name]
            for name in CLASS_NAMES],
        "Number of Images": [
            dataset_counts[name]
            for name in CLASS_NAMES]})

    largest_class = max(
        dataset_counts,
        key=dataset_counts.get)

    smallest_class = min(
        dataset_counts,
        key=dataset_counts.get)

    chart_col, info_col = st.columns(
        [2.2, 1],
        gap="large")

    with chart_col:
        chart_data = distribution_df.set_index("Class")
        st.bar_chart(
            chart_data,
            horizontal=True,
            x_label="Number of Images",
            y_label="Architectural Class",
            color="#879477",
            height=390)

    with info_col:
        st.markdown(
            """
            <div class="distribution-summary">
                <div class="summary-eyebrow">
                    DATASET SUMMARY
                </div>
            """,
            unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="distribution-item">
                <span>Largest Class</span>
                <strong>{CLASS_LABELS[largest_class]}</strong>
                <small>{dataset_counts[largest_class]:,} images</small>
            </div>

            <div class="distribution-item">
                <span>Smallest Class</span>
                <strong>{CLASS_LABELS[smallest_class]}</strong>
                <small>{dataset_counts[smallest_class]:,} images</small>
            </div>

            <div class="distribution-item">
                <span>Total Categories</span>
                <strong>{len(CLASS_NAMES)} Classes</strong>
                <small>Architectural heritage elements</small>
            </div>
            </div>
            """,
            unsafe_allow_html=True)

# MODEL ARCHITECTURES
def render_model_architectures():
    st.markdown("## Model Architectures")
    st.markdown(
        """
        <p class="section-description">
            HeritageVision uses two convolutional neural network
            architectures through transfer learning.
        </p>
        """,
        unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown(
            """
            <div class="model-card model-efficientnet">
                <div class="model-label">MODEL 01</div>
                <h3>EfficientNetB0</h3>
                <p>
                    A convolutional neural network architecture
                    that balances network depth, width, and
                    image resolution through compound scaling.
                </p>
                <div class="model-tag">Transfer Learning</div>
            </div>
            """,
            unsafe_allow_html=True)
    with col2:
        st.markdown(
            """
            <div class="model-card model-resnet">
                <div class="model-label">MODEL 02</div>
                <h3>ResNet50</h3>
                <p>
                    A deep convolutional neural network that
                    uses residual connections to support
                    effective training of deeper networks.
                </p>
                <div class="model-tag">Transfer Learning</div>
            </div>
            """,
            unsafe_allow_html=True)

# CLASSIFICATION WORKFLOW

def render_workflow():
    st.markdown("## How HeritageVision Works")

    st.markdown(
        """
        <p class="section-description">
            The image classification process consists of four
            main stages.
        </p>
        """,
        unsafe_allow_html=True
    )

    workflow = [
        (
            "01",
            "Image Input",
            "Upload an architectural heritage image "
            "through the application."
        ),
        (
            "02",
            "Image Preprocessing",
            "Convert the image to RGB and resize it "
            "to 224 × 224 pixels."
        ),
        (
            "03",
            "Deep Learning Prediction",
            "Process the image using EfficientNetB0 "
            "or ResNet50."
        ),
        (
            "04",
            "Classification Result",
            "Display the predicted class, confidence "
            "score, and prediction analysis."
        )
    ]

    columns = st.columns(4, gap="medium")

    for index, (number, title, description) in enumerate(workflow):

        with columns[index]:

            st.markdown(
                f"""
                <div class="workflow-card">
                    <div class="workflow-number">{number}</div>
                    <h4>{title}</h4>
                    <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

# =========================================================
# APPLICATION FEATURES
# =========================================================

def render_application_features():

    st.markdown("## Application Features")

    st.markdown(
        """
        <p class="section-description">
            HeritageVision provides several features to support
            architectural heritage image classification and analysis.
        </p>
        """,
        unsafe_allow_html=True
    )

    features = [
        (
            "01",
            "Image Classification",
            "Classify a single uploaded image and view its "
            "predicted architectural heritage category."
        ),
        (
            "02",
            "Batch Classification",
            "Classify multiple images in one process and "
            "review the prediction results."
        ),
        (
            "03",
            "Camera Classification",
            "Capture or use an image from a camera input "
            "for real-time classification."
        ),
        (
            "04",
            "Model Evaluation",
            "Explore model performance through evaluation "
            "metrics, confusion matrices, and classification reports."
        ),
        (
            "05",
            "Explainability",
            "Visualize image regions that influence the "
            "model's classification using Grad-CAM."
        )
    ]

    columns = st.columns(3, gap="medium")

    for index, (number, title, description) in enumerate(features):

        with columns[index % 3]:

            st.markdown(
                f"""
                <div class="workflow-card">
                    <div class="workflow-number">{number}</div>
                    <h4>{title}</h4>
                    <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

# =========================================================
# TECHNOLOGY STACK
# =========================================================

def render_technology_stack():

    st.markdown("## Technology Stack")

    st.markdown(
        """
        <p class="section-description">
            Technologies and libraries used to develop
            the HeritageVision application.
        </p>
        """,
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2, gap="large")

    with col1:

        st.markdown(
            """
            <div class="model-card">
                <div class="model-label">PROGRAMMING & DEEP LEARNING</div>
                <h3>Core Technologies</h3>
                <p>
                    Python · TensorFlow · Keras · NumPy · Pandas
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            """
            <div class="model-card">
                <div class="model-label">APPLICATION & VISUALIZATION</div>
                <h3>Development Tools</h3>
                <p>
                    Streamlit · Plotly · Matplotlib ·
                    Scikit-learn · Pillow
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

# FOOTER
def render_footer():
    st.markdown(
        """
        <div class="overview-footer">
            <strong>HeritageVision</strong>
            <p>
                Deep Learning-Based Classification of
                Architectural Heritage Elements
            </p>
            <span>© 2026 HeritageVision</span>
        </div>
        """,
        unsafe_allow_html=True)

# OVERVIEW PAGE
def render_overview():
    render_hero()
    render_featured_intro()
    st.divider()

    render_dataset_overview()
    st.divider()

    render_class_gallery()
    st.divider()

    render_dataset_distribution()
    st.divider()

    render_model_architectures()
    st.divider()

    render_workflow()
    st.divider()

    render_application_features()
    st.divider()

    render_technology_stack()
    st.divider()
    render_footer()
    
# MULTIPAGE NAVIGATION
overview_page = st.Page(
    render_overview,
    title="Overview",
    icon="🏠",
    default=True)
image_page = st.Page(
    "pages/1_Image_Classification.py",
    title="Image Classification",
    icon="🖼️")
batch_page = st.Page(
    "pages/2_Batch_Classification.py",
    title="Batch Classification",
    icon="📁")
camera_page = st.Page(
    "pages/3_Camera_Classification.py",
    title="Camera Classification",
    icon="📷")
evaluation_page = st.Page(
    "pages/4_Model_Evaluation.py",
    title="Model Evaluation",
    icon="📊")
explainability_page = st.Page(
    "pages/5_Explainability.py",
    title="Explainability",
    icon="🔍")
about_page = st.Page(
    "pages/6_About.py",
    title="About",
    icon="ℹ️")
all_pages = [
    overview_page,
    image_page,
    batch_page,
    camera_page,
    evaluation_page,
    explainability_page,
    about_page]
current_page = st.navigation(
    all_pages,
    position="hidden")

# CUSTOM HEADER & TOP NAVIGATION
with st.container(key="top_navigation"):

    brand_col, menu_col = st.columns(
        [1.45, 8.55],
        gap="small",
        vertical_alignment="center"
    )

    with brand_col:
        st.markdown(
            """
            <div class="top-brand">
                <span class="top-brand-icon">🏛️</span>
                <div class="top-brand-text">
                    <strong>HeritageVision</strong>
                    <small>Architectural Heritage</small>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with menu_col:
        nav_columns = st.columns(
            [0.85, 1.35, 1.35, 1.45, 1.35, 1.15, 0.75],
            gap="small",
            vertical_alignment="center"
        )

        navigation_items = [
            overview_page,
            image_page,
            batch_page,
            camera_page,
            evaluation_page,
            explainability_page,
            about_page
        ]

        for page, column in zip(navigation_items, nav_columns):
            with column:
                st.page_link(
                    page,
                    label=page.title,
                    icon=page.icon,
                    width="stretch"
                )


# =========================================================
# RUN SELECTED PAGE
# =========================================================

current_page.run()
