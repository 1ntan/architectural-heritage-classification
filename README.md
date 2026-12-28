# 🏛️ HeritageVision
### Image Classification of Architectural Heritage Elements Using Deep Learning

<p align="center">
  A Deep Learning-Based Web Application for Recognizing Architectural Heritage Elements
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-2.22-orange?logo=tensorflow" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Keras-3.15-red?logo=keras" alt="Keras">
  <img src="https://img.shields.io/badge/Streamlit-1.69-ff4b4b?logo=streamlit" alt="Streamlit">
  <img src="https://img.shields.io/badge/Classes-10-green" alt="Classes">
</p>

---

## 📑 Table of Contents

1. [Overview](#-overview)
2. [Dataset](#-dataset)
3. [Model Architecture](#-model-architecture)
4. [Performance Comparison](#-performance-comparison)
5. [Detailed Per-Class Performance](#-detailed-per-class-performance)
6. [Error Analysis](#-error-analysis)
7. [Comprehensive Model Comparison](#-comprehensive-model-comparison)
8. [Key Features](#-key-features)
9. [Installation](#-installation)
10. [Usage](#-usage)
11. [Results and Analysis](#-results-and-analysis)
12. [Live Demo](#-live-demo)
13. [Project Structure](#-project-structure)
14. [Technologies Used](#-technologies-used)
15. [Future Improvements](#-future-improvements)
16. [References](#-references)
17. [Contributors](#-contributors)
18. [License](#-license)
19. [Acknowledgements](#-acknowledgements)
20. [Contact](#-contact)
21. [Quick Stats](#-quick-stats)

---

## 🎯 Overview

**HeritageVision** is a deep learning-based image classification application developed to recognize architectural heritage elements from digital images.

This project implements transfer learning using two CNN architectures, **EfficientNetB0** and **ResNet50**, to classify architectural images into ten categories.

The trained models are integrated into an interactive web application built with Streamlit. The application supports single-image classification, batch classification, camera-based classification, model evaluation, and model explainability using Grad-CAM.

HeritageVision also incorporates an Out-of-Distribution (OOD) detection mechanism to identify images that may not belong to the supported architectural heritage categories.

### Project Objectives

1. Develop deep learning models for architectural heritage element classification.
2. Compare the performance of EfficientNetB0 and ResNet50.
3. Build an interactive web-based image classification application.
4. Apply Grad-CAM to visualize image regions influencing model predictions.
5. Implement OOD detection to identify potentially unfamiliar input images.

### Project Information

| Attribute | Description |
|---|---|
| Project Name | HeritageVision |
| Project Type | Image Classification |
| Course | Machine Learning |
| Institution | University of Muhammadiyah Malang |
| Framework | Streamlit |
| Main Models | EfficientNetB0 and ResNet50 |

---

## 📂 Dataset

This project uses the **Architectural Heritage Elements Dataset**, obtained from Kaggle.

**Dataset Source:** [Architectural Heritage Elements Dataset](https://www.kaggle.com/datasets/ikobzev/architectural-heritage-elements-image64-dataset)

### Dataset Information

| Attribute | Description |
|---|---|
| Dataset Name | Architectural Heritage Elements Dataset |
| Total Images | 10,235 |
| Number of Classes | 10 |
| Input Image Size | 224 × 224 pixels |
| Color Format | RGB |
| Image Format | JPG, JPEG, PNG |

### Dataset Classes

The dataset contains ten architectural heritage categories:

| No. | Class |
|---:|---|
| 1 | Altar |
| 2 | Apse |
| 3 | Bell Tower |
| 4 | Column |
| 5 | Dome (Inner) |
| 6 | Dome (Outer) |
| 7 | Flying Buttress |
| 8 | Gargoyle |
| 9 | Stained Glass |
| 10 | Vault |

### Dataset Split

The dataset was divided into training, validation, and testing subsets.

| Split | Images | Percentage |
|---|---:|---:|
| Training | 8,188 | 80% |
| Validation | 1,023 | 10% |
| Testing | 1,024 | 10% |
| **Total** | **10,235** | **100%** |

### Data Preprocessing

The following preparation steps were applied:

1. Organizing image data according to the ten classes.
2. Dividing the dataset into training, validation, and testing subsets.
3. Resizing images to 224 × 224 pixels.
4. Converting images into RGB format.
5. Applying architecture-specific image preprocessing.
6. Applying class weighting during model training.

> The original dataset is not included in this repository. Users can obtain it from the original Kaggle source.

---

## 🧠 Model Architecture

This project evaluates two CNN architectures using transfer learning with ImageNet-pretrained weights.

### 1. EfficientNetB0

EfficientNetB0 is a convolutional neural network architecture that uses compound scaling to balance network depth, width, and input resolution.

Its architecture is designed to provide computational efficiency while maintaining strong image classification capabilities.

**Key characteristics:**
- Compound scaling of network dimensions.
- Efficient feature extraction.
- ImageNet-pretrained weights.
- Adapted for ten architectural heritage categories.

### 2. ResNet50

ResNet50 is a 50-layer residual neural network that introduces shortcut connections to facilitate information and gradient propagation throughout the network.

Its residual learning mechanism helps address the degradation problem in deeper neural networks.

**Key characteristics:**
- Residual connections.
- Deep feature extraction.
- ImageNet-pretrained weights.
- Adapted for ten architectural heritage categories.

### Model Configuration

| Configuration | Value |
|---|---|
| Input Size | 224 × 224 × 3 |
| Number of Classes | 10 |
| Pretrained Weights | ImageNet |
| Learning Strategy | Transfer Learning |
| Class Weighting | Applied |
| Output Activation | Softmax |

### Architecture Workflow

```mermaid
flowchart TD
    A["Input Image<br/>224 × 224 × 3"] --> B["Image Preprocessing"]
    B --> C{"Selected Architecture"}
    C --> D["EfficientNetB0"]
    C --> E["ResNet50"]
    D --> F["Feature Extraction"]
    E --> F
    F --> G["Classification Head"]
    G --> H["Softmax Output"]
    H --> I["10 Architectural Classes"]
```

---

## 📊 Performance Comparison

Both models were evaluated using the same test dataset containing **1,024 images**.

### Overall Performance

| Evaluation Metric | EfficientNetB0 | ResNet50 |
|---|---:|---:|
| Accuracy | **96.68%** | 94.63% |
| Macro Precision | **95.76%** | 93.45% |
| Macro Recall | **96.17%** | 94.42% |
| Macro F1-Score | **95.87%** | 93.82% |
| Weighted Precision | **96.82%** | 94.79% |
| Weighted Recall | **96.68%** | 94.63% |
| Weighted F1-Score | **96.69%** | 94.62% |

### Accuracy Comparison

```text
EfficientNetB0  ████████████████████████████████████████████████  96.68%
ResNet50        ███████████████████████████████████████████████   94.63%
```

### Evaluation Artifacts

Detailed evaluation results are available in the repository.

**EfficientNetB0**

| File | Description |
|---|---|
| `metrics.json` | Overall evaluation metrics |
| `classification_report.csv` | Per-class evaluation metrics |
| `confusion_matrix.png` | Confusion matrix visualization |
| `training_curves.png` | Training and validation curves |
| `test_predictions.csv` | Individual test predictions |

**ResNet50**

| File | Description |
|---|---|
| `metrics.json` | Overall evaluation metrics |
| `classification_report.csv` | Per-class evaluation metrics |
| `confusion_matrix.png` | Confusion matrix visualization |
| `training_curves.png` | Training and validation curves |
| `test_predictions.csv` | Individual test predictions |

### Confusion Matrix

**EfficientNetB0**

![EfficientNetB0 Confusion Matrix](evaluation/efficientnetb0/confusion_matrix.png)

**ResNet50**

![ResNet50 Confusion Matrix](evaluation/resnet50/confusion_matrix.png)

### Training Curves

**EfficientNetB0**

![EfficientNetB0 Training Curves](evaluation/efficientnetb0/training_curves.png)

**ResNet50**

![ResNet50 Training Curves](evaluation/resnet50/training_curves.png)

### Best Performing Model

EfficientNetB0 achieved the best overall performance, with **96.68% accuracy** and **95.87% Macro F1-score**.

It outperformed ResNet50 across the reported macro-averaged evaluation metrics and achieved the strongest overall result in this experiment.

---

## 🎯 Detailed Per-Class Performance

Per-class evaluation provides a more detailed understanding of how well each model recognizes the ten architectural heritage categories.

The evaluation uses four metrics:

| Metric | Description |
|---|---|
| Precision | Proportion of predictions for a class that are correct |
| Recall | Proportion of actual samples correctly identified |
| F1-Score | Harmonic mean of precision and recall |
| Support | Number of actual test samples in a class |

### EfficientNetB0

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Altar | 98.77% | 96.39% | 97.56% | 83 |
| Apse | 95.74% | 88.24% | 91.84% | 51 |
| Bell Tower | 95.96% | 89.62% | 92.68% | 106 |
| Column | 98.41% | 96.88% | 97.64% | 192 |
| Dome (Inner) | 100.00% | 100.00% | 100.00% | 62 |
| Dome (Outer) | 93.65% | 100.00% | 96.72% | 118 |
| Flying Buttress | 80.85% | 95.00% | 87.36% | 40 |
| Gargoyle | 98.71% | 97.45% | 98.08% | 157 |
| Stained Glass | 99.04% | 99.04% | 99.04% | 104 |
| Vault | 96.49% | 99.10% | 97.78% | 111 |
| **Macro Average** | **95.76%** | **96.17%** | **95.87%** | **1,024** |
| **Weighted Average** | **96.82%** | **96.68%** | **96.69%** | **1,024** |

### ResNet50

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Altar | 97.30% | 86.75% | 91.72% | 83 |
| Apse | 85.71% | 94.12% | 89.72% | 51 |
| Bell Tower | 89.22% | 85.85% | 87.50% | 106 |
| Column | 96.91% | 97.92% | 97.41% | 192 |
| Dome (Inner) | 96.83% | 98.39% | 97.60% | 62 |
| Dome (Outer) | 93.60% | 99.15% | 96.30% | 118 |
| Flying Buttress | 84.44% | 95.00% | 89.41% | 40 |
| Gargoyle | 99.31% | 91.72% | 95.36% | 157 |
| Stained Glass | 98.06% | 97.12% | 97.58% | 104 |
| Vault | 93.16% | 98.20% | 95.61% | 111 |
| **Macro Average** | **93.45%** | **94.42%** | **93.82%** | **1,024** |
| **Weighted Average** | **94.79%** | **94.63%** | **94.62%** | **1,024** |

---

## 🔍 Error Analysis

Error analysis examines model performance beyond overall accuracy by identifying classes with comparatively lower precision, recall, and F1-score.

### EfficientNetB0

- **Highest F1-score:** Dome (Inner), with 100.00%.
- **Lowest F1-score:** Flying Buttress, with 87.36%.
- Flying Buttress achieved 95.00% recall but 80.85% precision.
- Apse and Bell Tower also recorded comparatively lower recall values.

### ResNet50

- **Highest F1-score:** Column, with 97.41%.
- **Lowest F1-score:** Bell Tower, with 87.50%.
- Altar recorded 86.75% recall.
- Bell Tower recorded 85.85% recall.
- Flying Buttress achieved 95.00% recall but 84.44% precision.

### Comparative Findings

- EfficientNetB0 achieved a Macro F1-score of 95.87%, compared with 93.82% for ResNet50.
- EfficientNetB0 achieved higher F1-scores on most classes.
- ResNet50 performed better on Apse and Flying Buttress.
- Both models may benefit from further improvements in distinguishing visually similar architectural categories.

The confusion matrices and individual test predictions can provide additional information about specific misclassification patterns.

---

## 📈 Comprehensive Model Comparison

| Aspect | EfficientNetB0 | ResNet50 |
|---|---|---|
| Architecture | Efficient CNN | Residual CNN |
| Pretrained Weights | ImageNet | ImageNet |
| Learning Strategy | Transfer Learning | Transfer Learning |
| Accuracy | **96.68%** | 94.63% |
| Macro F1-Score | **95.87%** | 93.82% |
| Overall Result | Best-performing model | Second-best model |

Based on the evaluation results, EfficientNetB0 is selected as the better-performing architecture in this experiment.

---

## 🚀 Key Features

### 1. Image Classification

Classifies a single uploaded image into one of the ten supported architectural heritage categories.

Features:
- Upload JPG, JPEG, or PNG images.
- Select a classification model.
- Display predicted class and confidence score.
- Show top predicted categories.
- Apply OOD detection.

### 2. Batch Classification

Processes multiple uploaded images and displays individual classification results.

Features:
- Upload multiple images.
- Perform batch inference.
- Display prediction results for each image.
- Identify potentially out-of-distribution images.

### 3. Camera Classification

Allows users to capture images using a connected camera and classify the captured architectural element.

Features:
- Capture images through the camera interface.
- Process images using the selected model.
- Display classification results.
- Apply OOD detection.

### 4. Model Evaluation

Provides an interactive dashboard for comparing the trained models.

Features:
- Overall performance comparison.
- Interactive evaluation visualizations.
- Confusion matrix visualization.
- Per-class classification metrics.

### 5. Explainability with Grad-CAM

Integrates **Gradient-weighted Class Activation Mapping (Grad-CAM)** to visualize image regions that contribute to model predictions.

This feature helps users understand which regions of an image influence the classification result.

### 6. Out-of-Distribution Detection

The application uses feature embeddings and cosine-distance-based reference comparisons to identify potentially unfamiliar input images.

The detector helps prevent images outside the supported categories from being presented as accepted architectural heritage predictions.

---

## ⚙️ Installation

### Prerequisites

- Python 3.12
- PDM package manager
- Git
- Git LFS

### 1. Clone the Repository

```bash
git clone https://github.com/1ntan/HeritageVision.git
cd HeritageVision
```

### 2. Install Dependencies

```bash
pip install pdm
pdm install
```

### 3. Download Model Files

Initialize Git LFS and download tracked model files:

```bash
git lfs install
git lfs pull
```

### 4. Run the Application

```bash
pdm run streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

---

## 💻 Usage

1. Open the HeritageVision application.
2. Navigate through the top navigation menu.
3. Select the desired classification feature.
4. Upload an image, upload multiple images, or capture an image using the camera.
5. Select a model where applicable.
6. View the classification results and confidence scores.
7. Explore model evaluation and Grad-CAM explainability.

### Prediction Workflow

```mermaid
flowchart TD
    A["Open HeritageVision"] --> B["Select Classification Feature"]
    B --> C["Provide Image Input"]
    C --> D["Select Model"]
    D --> E["Image Preprocessing"]
    E --> F["Model Prediction"]
    F --> G["OOD Detection"]
    G --> H{"Image Accepted?"}
    H -->|Yes| I["Display Classification Result"]
    H -->|No| J["Display Rejection Information"]
```

---

## 📈 Results and Analysis

The experimental results demonstrate that both EfficientNetB0 and ResNet50 can classify architectural heritage elements with strong performance on the test dataset.

EfficientNetB0 achieved 96.68% accuracy and 95.87% Macro F1-score, while ResNet50 achieved 94.63% accuracy and 93.82% Macro F1-score.

The results indicate that EfficientNetB0 performed better overall in this experiment.

In addition to classification performance, HeritageVision integrates Grad-CAM for explainability and OOD detection to improve the handling of unfamiliar images.

---

## 🌐 Live Demo

**Deployment Status:** Not specified.

A public deployment URL can be added here once the application is hosted.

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
│       ├── main.css
│       └── components.css
│
├── evaluation/
│   ├── efficientnetb0/
│   │   ├── metrics.json
│   │   ├── classification_report.csv
│   │   ├── confusion_matrix.png
│   │   ├── training_curves.png
│   │   └── test_predictions.csv
│   │
│   └── resnet50/
│       ├── metrics.json
│       ├── classification_report.csv
│       ├── confusion_matrix.png
│       ├── training_curves.png
│       └── test_predictions.csv
│
├── models/
│   ├── efficientnetb0_best.keras
│   ├── resnet50_best.keras
│   ├── class_names.json
│   └── ood/
│       ├── efficientnetb0_references.npz
│       ├── efficientnetb0_metadata.json
│       ├── resnet50_references.npz
│       └── resnet50_metadata.json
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
│   ├── __init__.py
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

### Directory and File Descriptions

| File or Directory | Description |
|---|---|
| `.streamlit/config.toml` | Streamlit application configuration. |
| `assets/samples/` | Sample images used by the application, if included. |
| `assets/styles/main.css` | Main application styling. |
| `assets/styles/components.css` | Styling for reusable interface components. |
| `evaluation/` | Stores model evaluation artifacts. |
| `metrics.json` | Stores overall evaluation metrics. |
| `classification_report.csv` | Stores per-class precision, recall, F1-score, and support. |
| `confusion_matrix.png` | Visualizes actual versus predicted classes. |
| `training_curves.png` | Stores training and validation curves. |
| `test_predictions.csv` | Stores individual test predictions. |
| `models/` | Contains trained model files and class information. |
| `efficientnetb0_best.keras` | Trained EfficientNetB0 model. |
| `resnet50_best.keras` | Trained ResNet50 model. |
| `class_names.json` | Stores the class names and output order. |
| `models/ood/` | Contains OOD reference embeddings and metadata. |
| `scripts/calibrate_ood.py` | Generates reference embeddings and calibrates OOD thresholds. |
| `splits/` | Contains CSV files for dataset partitions. |
| `train_split.csv` | Training image paths and labels. |
| `validation_split.csv` | Validation image paths and labels. |
| `test_split.csv` | Testing image paths and labels. |
| `utils/` | Reusable model and inference utilities. |
| `model_loader.py` | Loads trained models and class names. |
| `ood_detector.py` | Performs OOD detection. |
| `prediction.py` | Handles model prediction and inference. |
| `preprocessing.py` | Handles image preprocessing. |
| `pages/` | Contains individual Streamlit pages. |
| `app.py` | Main application entry point. |
| `pyproject.toml` | Project metadata and dependencies. |
| `pdm.lock` | Records resolved dependency versions. |
| `.gitattributes` | Defines Git attributes and Git LFS tracking. |
| `.gitignore` | Specifies files excluded from Git tracking. |
| `README.md` | Project documentation. |

---

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python 3.12 |
| Deep Learning | TensorFlow 2.22.0, Keras 3.15.1 |
| Model Architectures | EfficientNetB0, ResNet50 |
| Web Framework | Streamlit 1.69.0 |
| Data Processing | NumPy, Pandas |
| Image Processing | Pillow |
| Machine Learning Utilities | Scikit-learn |
| Visualization | Matplotlib, Seaborn, Plotly |
| Explainable AI | Grad-CAM |
| Package Management | PDM |
| Version Control | Git, GitHub, Git LFS |

---

## 🔮 Future Improvements

Potential future improvements include:

### 1. Dataset Expansion
- Increase the number of images for underrepresented categories.
- Include more architectural heritage styles.
- Improve image diversity across lighting conditions, camera angles, and image quality.

### 2. Model Optimization
- Explore additional transfer learning architectures.
- Experiment with fine-tuning strategies and hyperparameter optimization.
- Investigate ensemble learning.
- Evaluate performance on external datasets.

### 3. OOD Detection Enhancement
- Evaluate detection using more diverse out-of-distribution samples.
- Explore alternative distance metrics.
- Improve threshold calibration and rejection reliability.

### 4. Explainability Enhancement
- Explore additional explainable AI techniques.
- Compare Grad-CAM with alternative visualization methods.
- Improve interpretation of model attention across categories.

### 5. Application Development
- Develop a REST API.
- Improve inference efficiency.
- Explore mobile and edge-device deployment.
- Add prediction history and downloadable reports.

---

## 📚 References

### Dataset

- Ikobzev. *Architectural Heritage Elements Dataset*. Kaggle. [Dataset Link](https://www.kaggle.com/datasets/ikobzev/architectural-heritage-elements-image64-dataset)

### Model Architectures

- Tan, M., & Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. International Conference on Machine Learning (ICML). [Paper](https://arxiv.org/abs/1905.11946)
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. IEEE Conference on Computer Vision and Pattern Recognition (CVPR). [Paper](https://arxiv.org/abs/1512.03385)

### Explainable AI

- Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. IEEE International Conference on Computer Vision (ICCV). [Paper](https://arxiv.org/abs/1610.02391)

### Frameworks and Tools

- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Keras Documentation](https://keras.io/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Plotly Documentation](https://plotly.com/python/)

---

## 👩‍💻 Contributors

### Project Developer

**Intan Dwi Rahmadhani**

Responsibilities:
- Deep learning model development and training.
- Model evaluation and performance comparison.
- Streamlit application development.
- OOD detection integration.
- Grad-CAM explainability implementation.
- Project documentation.

**Institution:** University of Muhammadiyah Malang

---

## 📝 License

The project license has not yet been specified.

Please refer to the original dataset source for its applicable license and usage conditions.

---

## 🙏 Acknowledgements

This project was developed as part of the Machine Learning Final Practical Examination (UAP) at the University of Muhammadiyah Malang.

Special thanks to:
- The dataset contributors for providing the Architectural Heritage Elements Dataset.
- The TensorFlow and Keras teams for their deep learning frameworks.
- The Streamlit team for providing the web application framework.
- The open-source community for the tools and libraries used in this project.

---

## 📞 Contact

**Project:** HeritageVision  
**Developer:** Intan Dwi Rahmadhani  
**GitHub Repository:** Add the verified repository URL here.  
**Live Demo:** Not yet specified.

---

## 📊 Quick Stats

| Metric | Value |
|---|---:|
| Project | HeritageVision |
| Dataset Images | 10,235 |
| Dataset Classes | 10 |
| Models Evaluated | 2 |
| Best Model | EfficientNetB0 |
| Best Accuracy | **96.68%** |
| Best Macro F1-Score | **95.87%** |
| Test Images | 1,024 |
| Explainability | Grad-CAM |
| OOD Detection | Integrated |

---

<p align="center">
  <strong>HeritageVision</strong><br>
  Deep Learning for Architectural Heritage Recognition<br>
  Developed as part of the Machine Learning Final Practical Examination.
</p>
