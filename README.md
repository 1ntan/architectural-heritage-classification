# 🏛️ HeritageVision

### Image Classification of Architectural Heritage Elements Using Deep Learning

\<p align="center">   A Deep Learning-Based Web Application for Recognizing Architectural Heritage Elements \</p>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Model Architecture](#-model-architecture)
- [Performance Comparison](#-performance-comparison)
- [Key Features](#-key-features)
- [Installation](#-installation)
- [Usage](#-usage)
- [Results and Analysis](#-results-and-analysis)
- [Project Structure](#-project-structure)
- [Technologies Used](#-technologies-used)
- [Acknowledgements](#-acknowledgements)

---

## 📌 Overview

**HeritageVision** is a deep learning-based image classification application designed to recognize architectural heritage elements from digital images.

The project applies transfer learning using two Convolutional Neural Network (CNN) architectures, **EfficientNetB0** and **ResNet50**, to classify images into ten architectural heritage categories.

The trained models are integrated into an interactive web application built with Streamlit, allowing users to perform image classification, batch prediction, camera-based classification, model evaluation, and visual explainability.

### 🎯 Project Objectives

- Develop deep learning models for architectural heritage element classification.
- Compare the classification performance of EfficientNetB0 and ResNet50.
- Implement an interactive web-based classification application.
- Integrate explainable AI techniques to provide insights into model predictions.
- Implement Out-of-Distribution (OOD) detection to identify images that may not belong to the supported classes.

### ✨ Project Highlights

- 10 architectural heritage element classes.
- Two transfer learning architectures.
- Image, batch, and camera classification.
- Grad-CAM-based explainability.
- Out-of-Distribution detection.
- Interactive model evaluation dashboard.

---

## 📂 Dataset

This project uses the **Architectural Heritage Elements Dataset**, containing images of architectural elements belonging to ten different classes.

### Dataset Classes

| No. | Class           |
| --- | --------------- |
| 1   | Altar           |
| 2   | Apse            |
| 3   | Bell Tower      |
| 4   | Column          |
| 5   | Dome (Inner)    |
| 6   | Dome (Outer)    |
| 7   | Flying Buttress |
| 8   | Gargoyle        |
| 9   | Stained Glass   |
| 10  | Vault           |

### Data Preparation

The dataset was organized into three subsets:

- **Training Set** – Used to train the deep learning models.
- **Validation Set** – Used for model validation and OOD threshold calibration.
- **Testing Set** – Used for final model performance evaluation.

The images were resized to **224 × 224 pixels** to match the input dimensions of the selected architectures.

Class weighting was also applied during training to address differences in class distribution.

> Note: The original dataset is not included in this repository. The trained models and evaluation artifacts are provided separately.

---

## 🧠 Model Architecture

This project evaluates two CNN architectures using transfer learning with ImageNet-pretrained weights.

### 1. EfficientNetB0

EfficientNetB0 is a convolutional neural network architecture that uses compound scaling to balance network depth, width, and input resolution.

It is designed to achieve efficient computational performance while maintaining strong image classification capabilities.

### 2. ResNet50

ResNet50 is a 50-layer deep residual network that introduces shortcut connections to facilitate information and gradient propagation across network layers.

Its residual learning mechanism helps address the degradation problem in deeper neural networks.

### Model Configuration

| Configuration      | Value             |
| ------------------ | ----------------- |
| Input Image Size   | 224 × 224         |
| Number of Classes  | 10                |
| Pretrained Weights | ImageNet          |
| Learning Strategy  | Transfer Learning |
| Class Weighting    | Applied           |
| Output Layer       | 10 Classes        |

---

## 📊 Performance Comparison

Both models were evaluated using the same test dataset containing 1,024 images.

### Overall Performance

| Evaluation Metric | EfficientNetB0 | ResNet50 |
| ----------------- | -------------: | -------: |
| Accuracy          |     **96.68%** |   94.63% |
| Macro F1-Score    |     **95.87%** |   93.82% |

### Performance Visualization

The evaluation artifacts are available in the repository:

**EfficientNetB0**

- `evaluation/efficientnetb0/metrics.json`
- `evaluation/efficientnetb0/classification_report.csv`
- `evaluation/efficientnetb0/confusion_matrix.png`

**ResNet50**

- `evaluation/resnet50/metrics.json`
- `evaluation/resnet50/classification_report.csv`
- `evaluation/resnet50/confusion_matrix.png`

### Best Performing Model

Based on the reported test results, **EfficientNetB0 achieved better overall performance** than ResNet50, with higher accuracy and Macro F1-score.

Therefore, EfficientNetB0 is the stronger-performing model among the two evaluated architectures.

---

## 🚀 Key Features

### 1. Image Classification

Classifies a single uploaded image into one of the ten supported architectural heritage categories.

### 2. Batch Classification

Processes multiple uploaded images and provides classification results for each image.

### 3. Camera Classification

Allows users to capture images using a camera and classify the captured architectural element.

### 4. Model Evaluation

Provides interactive visualizations and performance metrics for comparing the trained models.

### 5. Explainability

Integrates Grad-CAM to visualize image regions that contribute to the model's classification decisions.

### 6. Out-of-Distribution (OOD) Detection

Uses feature embeddings and cosine-distance-based reference comparisons to identify images that may differ from the known architectural heritage classes.

This feature helps prevent the application from automatically presenting unsupported images as valid architectural heritage predictions.

---

## ⚙️ Installation

### Prerequisites

- Python 3.12
- PDM
- Git
- Git LFS

### 1. Clone the Repository

```bash
git clone https://github.com/1ntan/architectural-heritage-classification.git
cd architectural-heritage-classification
```

### 2. Install Dependencies

```bash
pdm install
```

### 3. Download Model Files

The trained model files and OOD reference files are managed using Git LFS.

Ensure Git LFS is installed and initialized:

```bash
git lfs install
git lfs pull
```

### 4. Run the Application

```bash
pdm run streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

---

## 💻 Usage

1. Run the Streamlit application.
2. Open the HeritageVision interface in your browser.
3. Select the desired classification feature from the navigation menu.
4. Upload an image, upload multiple images, or capture an image using the camera.
5. View the classification results and relevant visualizations.
6. Explore model evaluation and explainability features.

---

## 📈 Results and Analysis

The experimental results demonstrate that both EfficientNetB0 and ResNet50 can effectively classify architectural heritage elements.

EfficientNetB0 achieved an accuracy of **96.68%** and a Macro F1-score of **95.87%**, outperforming ResNet50 in the conducted evaluation.

The application also incorporates Grad-CAM for model explainability and OOD detection to improve the handling of images outside the supported classification categories.

These results indicate the potential of transfer learning-based CNN architectures for automated recognition of architectural heritage elements.

---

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
│
├── evaluation/
│   ├── efficientnetb0/
│   │   ├── metrics.json
│   │   ├── classification_report.csv
│   │   ├── confusion_matrix.png
│   │   └── test_predictions.csv
│   │
│   └── resnet50/
│       ├── metrics.json
│       ├── classification_report.csv
│       ├── confusion_matrix.png
│       └── test_predictions.csv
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
│   ├── 5_Explainability.py
│   └── 6_About.py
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
├── .gitattributes
├── .gitignore
└── README.md
```

---

## 🛠️ Technologies Used

| Category                   | Technologies                |
| -------------------------- | --------------------------- |
| Programming Language       | Python                      |
| Deep Learning              | TensorFlow, Keras           |
| Model Architectures        | EfficientNetB0, ResNet50    |
| Web Framework              | Streamlit                   |
| Data Processing            | NumPy, Pandas               |
| Data Visualization         | Matplotlib, Seaborn, Plotly |
| Machine Learning Utilities | Scikit-learn                |
| Image Processing           | Pillow                      |
| Version Control            | Git, GitHub, Git LFS        |

---

## 🙏 Acknowledgements

This project was developed as part of the **Machine Learning course – Final Practical Examination (UAP)**.

Special thanks to the lecturers, dataset contributors, and the open-source communities whose tools and resources supported the development of this project.

---

\<p align="center">   \<strong>HeritageVision\</strong>\<br>   Deep Learning for Architectural Heritage Recognition \</p>
