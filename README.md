# 🏛️ HeritageVision
### Image Classification of Architectural Heritage Elements Using Deep Learning

<p align="center">
  A Deep Learning-Based Web Application for Recognizing Architectural Heritage Elements
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python" alt="Python 3.12">
  <img src="https://img.shields.io/badge/TensorFlow-2.22-orange?logo=tensorflow" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Keras-3.15-red?logo=keras" alt="Keras">
  <img src="https://img.shields.io/badge/Streamlit-1.69-ff4b4b?logo=streamlit" alt="Streamlit">
  <img src="https://img.shields.io/badge/Models-2-blueviolet" alt="Two Models">
  <img src="https://img.shields.io/badge/Classes-10-green" alt="Ten Classes">
</p>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Model Architecture](#-model-architecture)
- [Performance Comparison](#-performance-comparison)
- [Detailed Per-Class Performance](#-detailed-per-class-performance)
- [Error Analysis](#-error-analysis)
- [Comprehensive Model Comparison](#-comprehensive-model-comparison)
- [Key Features](#-key-features)
- [Installation](#-installation)
- [Usage](#-usage)
- [Results and Analysis](#-results-and-analysis)
- [Live Demo](#-live-demo)
- [Project Structure](#-project-structure)
- [Technologies Used](#-technologies-used)
- [Future Improvements](#-future-improvements)
- [References](#-references)
- [Contributors](#-contributors)
- [License](#-license)
- [Acknowledgements](#-acknowledgements)
- [Contact](#-contact)
- [Quick Stats](#-quick-stats)

---

## 🎯 Overview

**HeritageVision** is a deep learning-based image classification application designed to recognize architectural heritage elements from digital images.

The project applies transfer learning using two Convolutional Neural Network (CNN) architectures, **EfficientNetB0** and **ResNet50**, to classify images into ten architectural heritage categories.

The trained models are integrated into an interactive web application built with Streamlit. Users can perform single-image classification, batch classification, camera-based classification, model evaluation, and visual explainability through Grad-CAM.

The application also incorporates an Out-of-Distribution (OOD) detection mechanism to identify images that may not belong to the supported architectural heritage categories.

### 🎓 Academic Context

- **Course:** Machine Learning
- **Institution:** University of Muhammadiyah Malang
- **Project Type:** Final Practical Examination (UAP)
- **Project Name:** HeritageVision

### 🎯 Project Objectives

1. Develop deep learning models for architectural heritage element classification.
2. Compare the classification performance of EfficientNetB0 and ResNet50.
3. Implement an interactive web-based image classification application.
4. Integrate explainable AI techniques to provide insights into model predictions.
5. Implement OOD detection to identify images outside the supported classification categories.

### ✨ Project Highlights

- 10 architectural heritage element classes.
- Two transfer learning architectures: EfficientNetB0 and ResNet50.
- Image, batch, and camera classification.
- Grad-CAM-based model explainability.
- Out-of-Distribution detection.
- Interactive model evaluation dashboard.
- Classification performance comparison and visualizations.

---

## 📂 Dataset

This project uses the **Architectural Heritage Elements Dataset**, which contains images of architectural elements belonging to ten different categories.

### Dataset Information

| Attribute | Description |
|---|---|
| Dataset Name | Architectural Heritage Elements Dataset |
| Source | [Kaggle Dataset](https://www.kaggle.com/datasets/ikobzev/architectural-heritage-elements-image64-dataset) |
| Total Images | 10,235 images based on split records |
| Number of Classes | 10 |
| Image Format | JPG, JPEG, PNG |
| Input Image Size | 224 × 224 pixels |
| Color Format | RGB |

### Dataset Classes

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

The dataset was divided into three subsets for model development and evaluation.

| Dataset Split | Number of Images | Percentage |
|---|---:|---:|
| Training | 8,188 | 80% |
| Validation | 1,023 | 10% |
| Testing | 1,024 | 10% |
| **Total** | **10,235** | **100%** |

### Data Preparation

The following preparation steps were applied:

1. Organizing image data according to the ten architectural heritage categories.
2. Dividing the dataset into training, validation, and testing subsets.
3. Resizing input images to **224 × 224 pixels**.
4. Converting images into RGB format.
5. Applying the preprocessing required by the selected model architectures.
6. Applying class weighting during training to address differences in class distribution.

### Dataset Distribution

The dataset split distribution is illustrated below.

```text
Training    80%  ████████████████████████████████████████
Validation  10%  █████
Testing     10%  █████
```

> **Note:** The original dataset is not included in this repository. Users must obtain the dataset from its original Kaggle source. The trained models, split files, and evaluation artifacts are maintained separately.

---

## 🧠 Model Architecture

This project evaluates two CNN architectures using transfer learning with ImageNet-pretrained weights.

### 1. EfficientNetB0

EfficientNetB0 is a convolutional neural network architecture that uses compound scaling to balance network depth, width, and input resolution.

The architecture is designed to achieve computational efficiency while maintaining strong image classification capabilities.

**Key Characteristics:**

- Uses compound scaling to balance model dimensions.
- Provides efficient feature extraction.
- Uses ImageNet-pretrained weights.
- Adapted for the classification of ten architectural heritage categories through transfer learning.

### 2. ResNet50

ResNet50 is a 50-layer deep residual network that introduces shortcut connections to facilitate information and gradient propagation across network layers.

Its residual learning mechanism helps address the degradation problem in deeper neural networks.

**Key Characteristics:**

- Uses residual connections.
- Supports deep feature extraction.
- Uses ImageNet-pretrained weights.
- Adapted for the classification of ten architectural heritage categories through transfer learning.

### Model Configuration

| Configuration | Value |
|---|---|
| Input Image Size | 224 × 224 |
| Number of Classes | 10 |
| Pretrained Weights | ImageNet |
| Learning Strategy | Transfer Learning |
| Class Weighting | Applied |
| Output Classes | 10 Architectural Heritage Categories |

### Model Architecture Overview

The general classification workflow for both architectures is illustrated below.

```mermaid
flowchart TD
    A["Input Image<br/>224 × 224 × 3"] --> B["Image Preprocessing"]
    B --> C{"Selected Model"}
    C --> D["EfficientNetB0<br/>ImageNet Weights"]
    C --> E["ResNet50<br/>ImageNet Weights"]
    D --> F["Feature Extraction"]
    E --> F
    F --> G["Classification Head"]
    G --> H["Softmax Output<br/>10 Classes"]
    H --> I["Predicted Class<br/>and Confidence Score"]
```

---

## 📊 Performance Comparison

Both models were evaluated using the same test dataset containing **1,024 images**.

### 🏆 Overall Performance

| Evaluation Metric | EfficientNetB0 | ResNet50 |
|---|---:|---:|
| Accuracy | **96.68%** | 94.63% |
| Macro F1-Score | **95.87%** | 93.82% |

### Performance Visualization

The following chart summarizes the accuracy comparison between the two models.

```text
Accuracy Comparison

EfficientNetB0  ████████████████████████████████████████████████  96.68%
ResNet50        ███████████████████████████████████████████████   94.63%
```

### Evaluation Artifacts

Detailed evaluation results are available in the repository.

**EfficientNetB0**

- `evaluation/efficientnetb0/metrics.json`
- `evaluation/efficientnetb0/classification_report.csv`
- `evaluation/efficientnetb0/confusion_matrix.png`
- `evaluation/efficientnetb0/training_curves.png`
- `evaluation/efficientnetb0/test_predictions.csv`

**ResNet50**

- `evaluation/resnet50/metrics.json`
- `evaluation/resnet50/classification_report.csv`
- `evaluation/resnet50/confusion_matrix.png`
- `evaluation/resnet50/training_curves.png`
- `evaluation/resnet50/test_predictions.csv`

### Confusion Matrix

The confusion matrix provides a visual representation of the classification results for each class.

**EfficientNetB0**

![EfficientNetB0 Confusion Matrix](evaluation/efficientnetb0/confusion_matrix.png)

**ResNet50**

![ResNet50 Confusion Matrix](evaluation/resnet50/confusion_matrix.png)

### Training Curves

The training curve images show the recorded training and validation performance over the training process.

**EfficientNetB0**

![EfficientNetB0 Training Curves](evaluation/efficientnetb0/training_curves.png)

**ResNet50**

![ResNet50 Training Curves](evaluation/resnet50/training_curves.png)

### Best Performing Model

Based on the reported test results, **EfficientNetB0 achieved better overall performance** than ResNet50.

EfficientNetB0 obtained an accuracy of 96.68% and a Macro F1-score of 95.87%, outperforming ResNet50 on both reported metrics.

Therefore, EfficientNetB0 is the stronger-performing model among the two evaluated architectures in this experiment.

---

## 🎯 Detailed Per-Class Performance

Per-class evaluation is important because overall accuracy alone does not describe how well a model recognizes each architectural heritage category.

The classification reports contain the following metrics for each class:

| Metric | Description |
|---|---|
| Precision | Proportion of predictions for a class that are correct |
| Recall | Proportion of actual samples of a class correctly identified |
| F1-Score | Harmonic mean of precision and recall |
| Support | Number of actual test samples belonging to a class |

The detailed results are available in:

- `evaluation/efficientnetb0/classification_report.csv`
- `evaluation/resnet50/classification_report.csv`

These files contain the per-class precision, recall, F1-score, and support values for both models.

---

## 🔍 Error Analysis

Error analysis is used to examine incorrect predictions and identify potential classification weaknesses.

### Confusion Matrix Analysis

A confusion matrix compares actual class labels with predicted class labels.

- Diagonal values represent correctly classified images.
- Off-diagonal values represent misclassified images.
- Larger off-diagonal values indicate more frequent classification errors between particular classes.

### Prediction Analysis

The application stores individual test predictions in:

- `evaluation/efficientnetb0/test_predictions.csv`
- `evaluation/resnet50/test_predictions.csv`

These files can be used to examine the actual labels, predicted labels, and prediction confidence values recorded during evaluation.

### Model Comparison

The confusion matrices and classification reports can be used to identify:

1. Classes with lower recall.
2. Classes that are frequently confused with other categories.
3. Differences in per-class performance between the two architectures.
4. Potential areas for future model improvement.

> Detailed error counts and specific class-confusion patterns should be interpreted directly from the corresponding evaluation files rather than assumed from the overall accuracy values.

---

## 📊 Comprehensive Model Comparison

### Strengths and Weaknesses

| Model | Strengths | Considerations |
|---|---|---|
| **EfficientNetB0** | Higher test accuracy and Macro F1-score in this experiment; efficient architecture | Performance should still be evaluated across individual classes and different image conditions |
| **ResNet50** | Deep residual architecture; strong feature extraction capabilities | Achieved lower overall test metrics than EfficientNetB0 in this experiment |

### Overall Comparison

| Aspect | EfficientNetB0 | ResNet50 |
|---|---|---|
| Architecture | Efficient CNN | Residual CNN |
| Pretrained Weights | ImageNet | ImageNet |
| Learning Strategy | Transfer Learning | Transfer Learning |
| Test Accuracy | **96.68%** | 94.63% |
| Macro F1-Score | **95.87%** | 93.82% |
| Overall Result | Best-performing model | Second-best model |

---

## 🚀 Key Features

### 1. 🖼️ Image Classification

Classifies a single uploaded image into one of the ten supported architectural heritage categories.

Features include:

- Upload an image in JPG, JPEG, or PNG format.
- Select EfficientNetB0 or ResNet50.
- Compare predictions from both models.
- Display prediction confidence.
- View the top predicted categories.
- Apply a confidence threshold.

### 2. 📁 Batch Classification

Processes multiple uploaded images and provides classification results for each image.

Features include:

- Upload multiple images.
- Perform classification in batches.
- Display individual prediction results.
- Identify images that are rejected by the OOD detection mechanism.
- Review the batch classification output.

### 3. 📷 Camera Classification

Allows users to capture images using a connected camera and classify the captured architectural element.

Features include:

- Capture images through the camera interface.
- Process captured images using the selected model.
- Display classification results.
- Apply OOD detection to the captured image.

### 4. 📊 Model Evaluation

Provides an interactive dashboard for comparing the performance of the trained models.

Features include:

- Accuracy and Macro F1-score comparison.
- Interactive performance visualizations.
- Confusion matrix visualization.
- Per-class classification metrics.
- Model performance analysis.

### 5. 🔬 Explainability with Grad-CAM

Integrates **Gradient-weighted Class Activation Mapping (Grad-CAM)** to visualize image regions that contribute to the model's classification decisions.

Grad-CAM helps users understand which parts of an architectural heritage image influence a model's prediction.

### 6. 🛡️ Out-of-Distribution Detection

The application incorporates OOD detection to identify images that may not belong to the supported architectural heritage categories.

The detector uses feature embeddings and cosine-distance-based reference comparisons to identify potentially unfamiliar images.

This mechanism helps prevent unsupported images from being automatically presented as valid architectural heritage predictions.

---

## ⚙️ Installation

### Prerequisites

- Python 3.12
- PDM package manager
- Git
- Git LFS
- Recommended: sufficient RAM for loading the trained models

### 1. Clone the Repository

```bash
git clone https://github.com/1ntan/architectural-heritage-classification.git
cd architectural-heritage-classification
```

### 2. Install Dependencies

Install the project dependencies using PDM:

```bash
pip install pdm
pdm install
```

### 3. Download Model Files

The trained model files and OOD reference files are managed using Git LFS.

Install and initialize Git LFS:

```bash
git lfs install
git lfs pull
```

The model files should be available in the `models/` directory after downloading.

### 4. Run the Application

Start the Streamlit application:

```bash
pdm run streamlit run app.py
```

The application will be available in your browser at:

```text
http://localhost:8501
```

---

## 💻 Usage

### Running the Application

1. Clone the HeritageVision repository.
2. Install the required dependencies.
3. Download the model files using Git LFS.
4. Run the Streamlit application.
5. Open HeritageVision in your browser.

### Using the Dashboard

1. Open the application and navigate through the top navigation menu.
2. Select the desired classification feature.
3. Upload an image, upload multiple images, or capture an image using the camera.
4. Select the model where applicable.
5. View the classification results and confidence scores.
6. Explore model evaluation and explainability features.

### Example Prediction Workflow

```mermaid
flowchart TD
    A["Open HeritageVision"] --> B["Select Classification Feature"]
    B --> C["Provide Image Input"]
    C --> D["Select Model"]
    D --> E["Preprocessing"]
    E --> F["Model Prediction"]
    F --> G["OOD Detection"]
    G --> H{"Image Accepted?"}
    H -->|Yes| I["Display Classification Result"]
    H -->|No| J["Display Rejection Information"]
```

---

## 📈 Results and Analysis

The experimental results demonstrate that both EfficientNetB0 and ResNet50 can classify architectural heritage elements with high performance on the test dataset.

EfficientNetB0 achieved:

- **96.68% Accuracy**
- **95.87% Macro F1-Score**

ResNet50 achieved:

- **94.63% Accuracy**
- **93.82% Macro F1-Score**

The results indicate that EfficientNetB0 performed better than ResNet50 in the conducted evaluation.

In addition to classification performance, HeritageVision integrates Grad-CAM for model explainability and OOD detection to improve the handling of images outside the supported classification categories.

These results demonstrate the potential of transfer learning-based CNN architectures for automated recognition of architectural heritage elements.

---

## 🌐 Live Demo

The live demo section can be updated when the application is deployed to a public hosting platform.

**Deployment Status:** Not specified.

Once available, add the Streamlit deployment URL here:

```text
https://your-heritagevision-app.streamlit.app/
```

### Application Features

- Single image classification.
- Batch image classification.
- Camera-based classification.
- Model evaluation dashboard.
- Grad-CAM explainability.
- Out-of-Distribution detection.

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

### File and Directory Descriptions

#### 1. `.streamlit/`

Contains Streamlit application configuration.

| File | Description |
|---|---|
| `config.toml` | Defines Streamlit application settings and configuration. |

#### 2. `assets/`

Contains static resources used by the application.

| Directory/File | Description |
|---|---|
| `samples/` | Sample images used by the application, if included. |
| `styles/main.css` | Main styling rules for the application interface. |
| `styles/components.css` | Styling rules for reusable interface components. |

#### 3. `evaluation/`

Stores model evaluation results for both architectures.

| File | Description |
|---|---|
| `metrics.json` | Stores overall evaluation metrics, including accuracy and Macro F1-score. |
| `classification_report.csv` | Stores per-class precision, recall, F1-score, and support. |
| `confusion_matrix.png` | Visualizes actual versus predicted class labels. |
| `training_curves.png` | Visualizes the recorded training and validation curves. |
| `test_predictions.csv` | Stores individual predictions generated on the test dataset. |

#### 4. `models/`

Contains the trained model files and supporting model information.

| File | Description |
|---|---|
| `efficientnetb0_best.keras` | Trained EfficientNetB0 model selected as the best checkpoint. |
| `resnet50_best.keras` | Trained ResNet50 model selected as the best checkpoint. |
| `class_names.json` | Stores the class names and their corresponding output order. |

The `ood/` directory contains supporting files for Out-of-Distribution detection.

| File | Description |
|---|---|
| `efficientnetb0_references.npz` | Stores EfficientNetB0 reference feature embeddings. |
| `efficientnetb0_metadata.json` | Stores EfficientNetB0 OOD metadata and calibration information. |
| `resnet50_references.npz` | Stores ResNet50 reference feature embeddings. |
| `resnet50_metadata.json` | Stores ResNet50 OOD metadata and calibration information. |

#### 5. `pages/`

Contains the individual Streamlit application pages.

| File | Description |
|---|---|
| `1_Image_Classification.py` | Handles single-image classification. |
| `2_Batch_Classification.py` | Handles classification of multiple images. |
| `3_Camera_Classification.py` | Handles camera-based image classification. |
| `4_Model_Evaluation.py` | Displays model evaluation metrics and interactive visualizations. |
| `5_Explainability.py` | Provides Grad-CAM-based model explainability. |

#### 6. `scripts/`

Contains supporting scripts used in the project.

| File | Description |
|---|---|
| `calibrate_ood.py` | Generates reference embeddings and calibrates OOD thresholds using training and validation data. |

#### 7. `splits/`

Contains CSV files defining the dataset partitions.

| File | Description |
|---|---|
| `train_split.csv` | Records the training image paths and class labels. |
| `validation_split.csv` | Records the validation image paths and class labels. |
| `test_split.csv` | Records the testing image paths and class labels. |

#### 8. `utils/`

Contains reusable modules for model loading, preprocessing, prediction, and OOD detection.

| File | Description |
|---|---|
| `__init__.py` | Initializes the Python utility package. |
| `model_loader.py` | Loads trained models and class names. |
| `ood_detector.py` | Performs Out-of-Distribution detection. |
| `prediction.py` | Handles image prediction and model inference. |
| `preprocessing.py` | Handles image preprocessing before inference. |

#### 9. Root Files

| File | Description |
|---|---|
| `app.py` | Main entry point of the Streamlit application. |
| `pyproject.toml` | Defines project metadata and dependencies managed by PDM. |
| `pdm.lock` | Records the resolved dependency versions for reproducible installation. |
| `.gitattributes` | Defines Git attributes, including Git LFS tracking rules. |
| `.gitignore` | Specifies files and directories excluded from Git tracking. |
| `README.md` | Project documentation. |

> **Note:** The original dataset directory is intentionally excluded from the repository. Model files and other large artifacts are managed separately through Git LFS where configured.

---

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python 3.12 |
| Deep Learning Framework | TensorFlow 2.22.0, Keras 3.15.1 |
| Model Architectures | EfficientNetB0, ResNet50 |
| Web Framework | Streamlit 1.69.0 |
| Data Processing | NumPy, Pandas |
| Image Processing | Pillow |
| Machine Learning Utilities | Scikit-learn |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Explainable AI | Grad-CAM |
| Package Management | PDM |
| Version Control | Git, GitHub, Git LFS |

---

## 🔮 Future Improvements

The following improvements are proposed as potential future development directions.

### 1. Dataset Expansion

- Increase the number of images for underrepresented classes.
- Include more diverse architectural heritage styles.
- Improve dataset diversity across lighting, camera angles, and image quality.

### 2. Model Optimization

- Explore additional transfer learning architectures.
- Experiment with fine-tuning strategies and hyperparameter optimization.
- Investigate ensemble learning to combine predictions from multiple models.
- Evaluate model performance on external datasets.

### 3. OOD Detection Enhancement

- Evaluate OOD detection using more diverse out-of-distribution samples.
- Explore alternative distance metrics and threshold calibration strategies.
- Improve the reliability of rejection decisions for unfamiliar images.

### 4. Explainability Enhancement

- Explore additional explainable AI methods.
- Compare Grad-CAM with alternative visualization techniques.
- Improve the interpretation of model attention across architectural categories.

### 5. Application Development

- Develop a REST API for integration with other applications.
- Improve application deployment and inference efficiency.
- Explore mobile and edge-device deployment.
- Add more detailed prediction history and reporting capabilities.

---

## 📚 References

### Dataset

- Ikobzev. *Architectural Heritage Elements Dataset*. Kaggle. [Dataset Link](https://www.kaggle.com/datasets/ikobzev/architectural-heritage-elements-image64-creativecommons)

### Model Architectures

- Tan, M., & Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. International Conference on Machine Learning (ICML). [Paper](https://arxiv.org/abs/1905.11946)
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. IEEE Conference on Computer Vision and Pattern Recognition (CVPR). [Paper](https://arxiv.org/abs/1512.03385)

### Explainable AI

- Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. IEEE International Conference on Computer Vision (ICCV). [Paper](https://arxiv.org/abs/1610.02391)

### Tools and Frameworks

- TensorFlow. [Official Documentation](https://www.tensorflow.org/)
- Keras. [Official Documentation](https://keras.io/)
- Streamlit. [Official Documentation](https://docs.streamlit.io/)
- Plotly. [Official Documentation](https://plotly.com/python/)

---

## 👩‍💻 Contributors

### Project Developer

**Intan Dwi Rahmadhani**

- Deep learning model development and training.
- Model evaluation and performance comparison.
- Streamlit web application development.
- OOD detection integration.
- Grad-CAM explainability implementation.
- Project documentation.

### Academic Context

- **Institution:** University of Muhammadiyah Malang
- **Course:** Machine Learning
- **Project:** Final Practical Examination (UAP)

---

## 📝 License

The project license has not yet been specified.

The dataset is obtained from Kaggle. Users should refer to the original dataset page for its applicable license and usage conditions.

---

## 🙏 Acknowledgements

This project was developed as part of the **Machine Learning course – Final Practical Examination (UAP)** at the University of Muhammadiyah Malang.

Special thanks to:

- The dataset contributors for providing the Architectural Heritage Elements Dataset.
- The TensorFlow and Keras teams for providing deep learning frameworks.
- The Streamlit team for providing the web application framework.
- The open-source community for the tools, libraries, and resources used in this project.
- The course lecturers for their academic guidance and support.

---

## 📞 Contact

### Project Links

- **GitHub Repository:** [HeritageVision](https://github.com/1ntan/architectural-heritage-classification)
- **Dataset:** [Architectural Heritage Elements Dataset](https://www.kaggle.com/datasets/ikobzev/architectural-heritage-elements-image64-dataset)
- **Live Demo:** Not yet specified.

---

## 📊 Quick Stats

<div align="center">

| Metric | Value |
|---|---:|
| 🏛️ Project | HeritageVision |
| 📦 Dataset Images | 10,235 |
| 🗂️ Dataset Classes | 10 |
| 🧠 Models Evaluated | 2 |
| 🎯 Best Accuracy | **96.68%** |
| 🏆 Best Macro F1-Score | **95.87%** |
| 🖼️ Test Images | 1,024 |
| 🔍 Explainability | Grad-CAM |
| 🛡️ OOD Detection | Integrated |

</div>

---

<p align="center">
  <strong>HeritageVision</strong><br>
  Deep Learning for Architectural Heritage Recognition<br><br>
  Developed as part of the Machine Learning Final Practical Examination (UAP).
</p>

**Last Updated:** December 2026
