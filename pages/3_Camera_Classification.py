
import streamlit as st
from PIL import Image
from pathlib import Path

from utils.model_loader import load_model, load_class_names
from utils.prediction import predict_image
from utils.ood_detector import check_ood


# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Camera Classification | HeritageVision",
    page_icon="📷",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent.parent
STYLES_DIR = BASE_DIR / "assets" / "styles"

CONFIDENCE_THRESHOLD = 0.60


# ==========================================
# LOAD GLOBAL CSS
# ==========================================
def load_css(file_path):
    if file_path.exists():
        with open(file_path, "r", encoding="utf-8") as file:
            st.markdown(
                f"<style>{file.read()}</style>",
                unsafe_allow_html=True
            )


load_css(STYLES_DIR / "main.css")
load_css(STYLES_DIR / "components.css")


# ==========================================
# PAGE HEADER
# ==========================================
st.markdown(
    """
    <div class="hero-section">
        <div class="hero-eyebrow">
            COMPUTER VISION · IMAGE ANALYSIS
        </div>
        <h1 class="main-title">Camera Classification</h1>
        <p class="subtitle">
            Capture architectural heritage elements directly
            using your device camera.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()

st.markdown(
    "Ambil gambar secara langsung menggunakan kamera untuk "
    "mengidentifikasi elemen arsitektur warisan."
)


# ==========================================
# LOAD CLASS NAMES
# ==========================================
try:
    class_names = load_class_names()
except Exception as e:
    st.error(f"Gagal memuat nama kelas: {e}")
    st.stop()


# ==========================================
# CLASSIFICATION SETTINGS
# ==========================================
st.subheader("Pengaturan Klasifikasi")

col1, col2 = st.columns([2, 1])

with col1:
    model_option = st.selectbox(
        "Pilih Model",
        [
            "EfficientNetB0",
            "ResNet50",
            "Bandingkan Kedua Model"
        ]
    )

with col2:
    st.metric("Jumlah Kelas", len(class_names))

st.caption(
    "Gambar harus memenuhi ambang keyakinan minimal 60% "
    "dan lolos pemeriksaan Out-of-Distribution (OOD)."
)

st.divider()


# ==========================================
# CAMERA INPUT
# ==========================================
st.subheader("Ambil Gambar")

st.caption(
    "Arahkan kamera ke elemen arsitektur yang ingin diklasifikasikan."
)

camera_image = st.camera_input(
    "Ambil gambar menggunakan kamera",
    key="heritage_camera_input"
)


# ==========================================
# DISPLAY CAPTURED IMAGE
# ==========================================
if camera_image is not None:

    image = Image.open(camera_image).convert("RGB")

    image_col, info_col = st.columns([1.3, 1])

    with image_col:
        st.image(
            image,
            caption="Gambar yang Diambil",
            use_container_width=True
        )

    with info_col:
        st.markdown("### Informasi Gambar")
        st.write(f"**Ukuran gambar:** {image.width} × {image.height}")
        st.write("**Format:** RGB")
        st.write(f"**Model:** {model_option}")

    st.divider()

    # ==========================================
    # RUN CLASSIFICATION
    # ==========================================
    if st.button(
        "Mulai Klasifikasi",
        type="primary",
        use_container_width=True
    ):

        selected_models = (
            ["EfficientNetB0", "ResNet50"]
            if model_option == "Bandingkan Kedua Model"
            else [model_option]
        )

        results = []

        progress = st.progress(0)
        status = st.empty()

        try:
            for index, model_name in enumerate(selected_models):

                status.info(f"Memuat {model_name}...")

                model = load_model(model_name)

                status.info(
                    f"Mengklasifikasikan gambar menggunakan {model_name}..."
                )

                result = predict_image(
                    image=image,
                    model=model,
                    model_name=model_name,
                    class_names=class_names,
                    top_k=3
                )

                # Confidence validation
                confidence_passed = (
                    result["confidence"] >= CONFIDENCE_THRESHOLD
                )

                # OOD validation
                ood_result = check_ood(
                    image=image,
                    model_name=model_name,
                    predicted_class=result["predicted_class"]
                )

                # Combined validation
                accepted = confidence_passed and ood_result["accepted"]

                result["confidence_passed"] = confidence_passed
                result["ood"] = ood_result
                result["accepted"] = accepted

                results.append(result)

                progress.progress((index + 1) / len(selected_models))

            st.session_state.camera_results = results

            status.success("Klasifikasi kamera berhasil diselesaikan!")

        except Exception as e:
            st.session_state.camera_results = None
            status.empty()
            st.error(f"Terjadi kesalahan saat klasifikasi: {e}")


# ==========================================
# DISPLAY CLASSIFICATION RESULTS
# ==========================================
if st.session_state.get("camera_results"):

    st.divider()
    st.subheader("Hasil Klasifikasi")

    results = st.session_state.camera_results

    result_columns = st.columns(len(results))

    for index, result in enumerate(results):

        with result_columns[index]:

            st.markdown(f"### {result['model_name']}")

            if result["accepted"]:

                st.success("✓ Gambar Diterima")

                predicted_class = (
                    result["predicted_class"]
                    .replace("_", " ")
                    .title()
                )

                st.markdown("**Hasil Klasifikasi**")
                st.subheader(predicted_class)

                st.metric(
                    "Tingkat Keyakinan",
                    f"{result['confidence'] * 100:.2f}%"
                )

                st.markdown("#### Top 3 Predictions")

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
                        f"{rank}. **{class_name}** — {confidence:.2f}%"
                    )

                    st.progress(
                        min(max(prediction["confidence"], 0.0), 1.0)
                    )

                st.caption(
                    "Gambar memenuhi ambang keyakinan "
                    "dan lolos pemeriksaan OOD."
                )

            else:

                st.error("✕ Gambar Ditolak")

                if not result["confidence_passed"]:
                    st.warning(
                        "Alasan penolakan: tingkat keyakinan model "
                        f"({result['confidence'] * 100:.2f}%) "
                        "berada di bawah ambang 60%."
                    )

                elif not result["ood"]["accepted"]:
                    st.warning(
                        "Alasan penolakan: gambar berada di luar "
                        "distribusi kategori arsitektur yang didukung. "
                        f"Jarak fitur ({result['ood']['distance']:.4f}) "
                        "melebihi batas validasi "
                        f"({result['ood']['threshold']:.4f})."
                    )

                st.caption(
                    "Hasil klasifikasi tidak ditampilkan karena "
                    "gambar tidak memenuhi persyaratan sistem."
                )

            st.metric(
                "Waktu Inferensi",
                f"{result['inference_time']:.2f} detik"
            )

            st.divider()


    # ==========================================
    # MODEL COMPARISON
    # ==========================================
    if len(results) == 2:

        st.subheader("Perbandingan Model")

        comparison_data = {
            "Model": [
                result["model_name"] for result in results
            ],
            "Predicted Class": [
                (
                    result["predicted_class"].replace("_", " ").title()
                    if result["accepted"]
                    else "-"
                )
                for result in results
            ],
            "Confidence (%)": [
                round(result["confidence"] * 100, 2)
                for result in results
            ],
            "OOD Distance": [
                round(result["ood"]["distance"], 4)
                for result in results
            ],
            "OOD Threshold": [
                round(result["ood"]["threshold"], 4)
                for result in results
            ],
            "Status": [
                "Diterima" if result["accepted"] else "Ditolak"
                for result in results
            ],
            "Inference Time (sec)": [
                round(result["inference_time"], 4)
                for result in results
            ]
        }

        st.dataframe(
            comparison_data,
            use_container_width=True,
            hide_index=True
        )

else:
    st.info(
        "Ambil gambar menggunakan kamera, kemudian tekan "
        "**Mulai Klasifikasi** untuk melihat hasilnya."
    )
