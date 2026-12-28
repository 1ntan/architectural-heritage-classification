
<div align="center">

# 🏛️ HeritageVision

### Image Classification of Architectural Heritage Elements Using Deep Learning

An image classification application for identifying 10 architectural heritage elements using EfficientNetB0 and ResNet50 with transfer learning.

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-orange.svg)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.69-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**[Live Demo](https://architectural-heritage-classification-uaps7.streamlit.app/)**

</div>

---

## 📌 Overview

HeritageVision is a deep learning-based web application designed to classify architectural heritage elements from digital images.

The application implements two transfer learning models, **EfficientNetB0** and **ResNet50**, to recognize architectural elements across 10 different categories.

It also provides model evaluation, batch image classification, camera-based classification, and Grad-CAM visualization to help users understand model predictions.

## ✨ Features

| Feature | Description |
|---|---|
| Image Classification | Classify a single uploaded image. |
| Batch Classification | Classify multiple images in one process. |
| Camera Classification | Classify images captured using a camera. |
| Model Evaluation | Explore accuracy, precision, recall, F1-score, and confusion matrices. |
| Grad-CAM Explainability | Visualize image regions influencing model predictions. |
| OOD Detection | Identify images that may not belong to the supported architectural categories. |

## 🖥️ Application Preview

Visit the [Live Demo](https://architectural-heritage-classification-uaps7.streamlit.app/) to explore the application.

## 🏗️ System Architecture

The application uses two pretrained deep learning architectures with transfer learning.

```mermaid
flowchart TD
    A["Input Architectural Image"] --> B["Image Preprocessing"]
    B --> C["Resize to 224 × 224"]
    C --> D{"Select Model"}
    D --> E["EfficientNetB0"]
    D --> F["ResNet50"]
    E --> G["Classification Output"]
    F --> G
    G --> H["OOD Detection"]
    H --> I["Prediction Result"]
    I --> J["Predicted Class & Confidence"]
    I --> K["Grad-CAM Visualization"]

    style A fill:#E9DFCE,stroke:#A96F50,color:#403A32
    style D fill:#E9DFCE,stroke:#A96F50,color:#403A32
    style G fill:#E9DFCE,stroke:#A96F50,color:#403A32
    style H fill:#E9DFCE,stroke:#87927A,color:#403A32
    style I fill:#E9DFCE,stroke:#87927A,color:#403A32
```

## 🔄 Classification Workflow

The classification process consists of four main stages:

```mermaid
flowchart LR
    A["01<br/>Image Input"] --> B["02<br/>Preprocessing"]
    B --> C["03<br/>Deep Learning Prediction"]
    C --> D["04<br/>Classification Result"]

    style A fill:#F5F0E6,stroke:#A96F50,color:#403A32
    style B fill:#F5F0E6,stroke:#A96F50,color:#403A32
    style C fill:#F5F0E6,stroke:#87927A,color:#403A32
    style D fill:#F5F0E6,stroke:#87927A,color:#403A32
```

1. **Image Input:** Upload an architectural heritage image.
2. **Preprocessing:** Convert the image to RGB and resize it to 224 × 224 pixels.
3. **Deep Learning Prediction:** Process the image using the selected model.
4. **Classification Result:** Display the predicted class, confidence score, and supporting visualizations.

## 🧠 Deep Learning Models

### EfficientNetB0

EfficientNetB0 is a convolutional neural network architecture that balances network depth, width, and image resolution through compound scaling.

### ResNet50

ResNet50 is a deep residual network that uses shortcut connections to support effective training of deeper neural networks.

Both architectures are implemented using transfer learning with pretrained ImageNet weights.

## 📊 Model Performance

The models were evaluated using the test dataset.

| Evaluation Metric | EfficientNetB0 | ResNet50 |
|---|---:|---:|
| Accuracy | 96.68% | 94.63% |
| Macro F1-Score | 95.87% | 93.82% |

EfficientNetB0 achieved the highest accuracy and Macro F1-score among the two evaluated models.

## 🏛️ Classification Categories

HeritageVision supports 10 architectural heritage categories:

1. Altar
2. Apse
3. Bell Tower
4. Column
5. Dome (Inner)
6. Dome (Outer)
7. Flying Buttress
8. Gargoyle
9. Stained Glass
10. Vault

## 📁 Project Structure

```text
HeritageVision/
│
├── .streamlit/
│   └── config.toml
│
├── assets/
│   ├── samples/
│   └── styles/
│       ├── main.css
│       └── components.css
│
├── evaluation/
│   ├── efficientnetb0/
│   └── resnet50/
│
├── models/
│   ├── efficientnetb0_best.keras
│   ├── resnet50_best.keras
│   ├── class_names.json
│   └── ood/
│
├── pages/
│   ├── 1_Image_Classification.py
│   ├── 2_Batch_Classification.py
│   ├── 3_Camera_Classification.py
│   ├── 4_Model_Evaluation.py
│   └── 5_Explainability.py
│
├── scripts/
│   └── calibrate_ood.py
│
├── splits/
│   ├── train_split.csv
│   ├── validation_split.csv
│   └── test_split.csv
│
├── utils/
│   ├── model_loader.py
│   ├── ood_detector.py
│   ├── prediction.py
│   └── preprocessing.py
│
├── app.py
├── pyproject.toml
├── pdm.lock
└── README.md
```

## ⚙️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Data Processing | NumPy, Pandas |
| Image Processing | Pillow |
| Visualization | Matplotlib, Plotly |
| Machine Learning Utilities | Scikit-learn |
| Web Application | Streamlit |
| Dependency Management | PDM |

## 🚀 Installation and Usage

### 1. Clone Repository

```bash
git clone https://github.com/1ntan/architectural-heritage-classification.git

cd architectural-heritage-classification
```

### 2. Install Dependencies

```bash
pip install pdm
pdm install
```

### 3. Run the Application

```bash
pdm run streamlit run app.py
```

### 4. Open in Browser

The application will be available at:

```text
http://localhost:8501
```

## 📈 Evaluation

Model evaluation includes:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Confusion Matrix
- Classification Report

Grad-CAM is also implemented to visualize image regions that contribute to the model's classification predictions.

## 👩‍💻 Author

**Shefira Marizcha**

Informatics Engineering — Data Science

Universitas Muhammadiyah Malang

---

<div align="center">

**HeritageVision**

*Deep Learning for Architectural Heritage Image Classification*

</div>
