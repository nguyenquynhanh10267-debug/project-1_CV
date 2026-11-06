# 🇻🇳 Vietnam Traffic Sign Recognition

**A Computer Vision project for detecting and recognizing Vietnamese traffic signs using traditional Machine Learning, Deep Learning, and Object Detection models.**

---

## 1. Introduction

Traffic sign recognition is an important application of Computer Vision (CV) that contributes to intelligent transportation systems and road safety.

This project aims to develop a system capable of detecting and recognizing Vietnamese traffic signs from images and videos. By combining traditional image processing techniques, Machine Learning, and Deep Learning, the project investigates different approaches to traffic sign classification and object detection.

The system explores three main model approaches:

- **Support Vector Classifier (SVC):** A traditional Machine Learning approach using handcrafted image features.
- **Convolutional Neural Network (CNN):** A Deep Learning approach that automatically extracts visual features from images.
- **You Only Look Once (YOLO):** A real-time object detection approach that identifies both the locations and categories of traffic signs.

The final objective is to integrate the trained models into a web application where users can upload traffic videos and receive annotated videos containing detected traffic signs, bounding boxes, class labels, and confidence scores.

## 2. Project Objectives

The project focuses on the following objectives:

### 2.1. Image Processing

Explore traditional image processing techniques to analyze and extract meaningful information from traffic sign images.

Techniques include:

- Color Space Conversion (RGB, HSV, Grayscale).
- Gaussian Blur.
- Image Thresholding.
- Color Segmentation.
- Canny Edge Detection.
- Contour Detection.
- Histogram of Oriented Gradients (HOG).
- Morphological Operations.

### 2.2. Traffic Sign Classification

Develop and compare traditional Machine Learning and Deep Learning models for classifying Vietnamese traffic signs.

Models:

- HOG + Support Vector Classifier (SVC).
- Custom Convolutional Neural Network (CNN).

Optional extensions:

- ResNet18.
- MobileNetV2.

### 2.3. Traffic Sign Detection

Apply YOLO to detect multiple traffic signs in road scenes.

The detection model should provide:

- Bounding box coordinates.
- Predicted traffic sign classes.
- Confidence scores.

### 2.4. Video Recognition

Develop a video processing pipeline that:

1. Accepts an input traffic video.
2. Extracts individual frames.
3. Detects traffic signs in each frame.
4. Draws bounding boxes and class labels.
5. Generates an annotated output video.

Optional extension: Object tracking using ByteTrack, SORT, or DeepSORT.

### 2.5. Model Evaluation and Comparison

Evaluate model performance in terms of both predictive quality and computational efficiency.

The project considers:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Mean Average Precision (mAP).
- Training time.
- Inference time.
- Frames Per Second (FPS).
- Model size.

### 2.6. Web Application

Develop a web application that allows users to upload traffic videos, configure detection parameters, view recognition results, and download processed videos.

---

## 3. System Overview

The proposed system consists of the following processing stages:

```text
                  INPUT
             Traffic Video
                   |
                   v
           VIDEO PROCESSING
          Frame Extraction
                   |
                   v
         TRAFFIC SIGN DETECTION
                  YOLO
                   |
                   v
       TRAFFIC SIGN RECOGNITION
       Bounding Box + Class ID
          + Confidence Score
                   |
                   v
            POST-PROCESSING
        NMS / Tracking (Optional)
                   |
                   v
          VIDEO ANNOTATION
       Bounding Boxes + Labels
                   |
                   v
             OUTPUT VIDEO
                   |
                   v
           WEB APPLICATION
        Upload / Preview / Download
```

In addition to the main YOLO-based video pipeline, SVC and CNN are developed as classification models for experimental comparison.

---

## 4. Dataset

### 4.1. Dataset Source

The project uses the **Vietnam Traffic Sign dataset from Kaggle**.

- Dataset name: Vietnam Traffic Sign
- Source: Kaggle
- Dataset URL: [Insert Kaggle dataset URL]
- License: [Check and specify the dataset license]

### 4.2. Dataset Description

The dataset contains images of Vietnamese traffic signs belonging to different categories.

The dataset is used for:

- Traffic sign classification.
- Traffic sign detection (when bounding box annotations are available).
- Model training and evaluation.
- Image processing experiments.

Detailed dataset statistics will be documented in `docs/DATASET.md`.

### 4.3. Data Preparation

The data preparation pipeline includes:

1. Inspecting image formats and dimensions.
2. Checking corrupted and duplicated images.
3. Verifying class labels.
4. Analyzing class distribution.
5. Cropping traffic sign regions when necessary.
6. Resizing and normalizing images.
7. Applying data augmentation.
8. Splitting data into training, validation, and testing sets.

### 4.4. Dataset Splitting

The proposed data split is:

| Dataset | Percentage | Purpose |
|---|---:|---|
| Training | 70% | Train models |
| Validation | 15% | Tune hyperparameters |
| Testing | 15% | Evaluate final performance |

Stratified splitting is used for classification to preserve class distributions.

For video-based evaluation, data should be separated by video source or recording sequence to reduce data leakage.

### 4.5. Dataset Structure

The dataset directory is organized into raw and processed data, with separate image and annotation files where applicable.

---

## 5. Methodology

The project is divided into three main model development approaches.

### 5.1. Image Processing

Traditional image processing techniques are applied to understand traffic sign characteristics and improve image quality.

| Technique | Purpose |
|---|---|
| RGB to HSV | Analyze color information |
| Grayscale | Reduce image complexity |
| Gaussian Blur | Remove image noise |
| Thresholding | Separate foreground and background |
| Color Segmentation | Extract candidate traffic sign regions |
| Canny Edge Detection | Detect image edges |
| Contour Detection | Identify object boundaries |
| HOG | Extract shape and gradient features |
| Morphological Operations | Remove noise and refine regions |

These techniques provide the foundation for traditional Machine Learning and image analysis experiments.

### 5.2. Traditional Machine Learning – HOG + SVC

The first classification approach uses handcrafted features combined with a Support Vector Classifier.

**Pipeline:**

```text
Input Image
     |
     v
Grayscale Conversion
     |
     v
Image Resizing
     |
     v
HOG Feature Extraction
     |
     v
Feature Vector
     |
     v
SVC Classification
     |
     v
Predicted Traffic Sign Class
```

HOG extracts gradient-based features that represent the shapes and structures of traffic signs.

SVC learns decision boundaries to distinguish between different traffic sign categories.

Potential experiments:

- Linear Kernel.
- RBF Kernel.
- Different values of C.
- Different values of gamma.
- Different HOG configurations.

### 5.3. Deep Learning – CNN

The second classification approach uses Convolutional Neural Networks to automatically learn visual features from traffic sign images.

**Proposed architecture:**

```text
Input Image (64 x 64 x 3)
          |
          v
      Conv2D
          |
          v
        ReLU
          |
          v
     MaxPooling
          |
          v
      Conv2D
          |
          v
     MaxPooling
          |
          v
       Flatten
          |
          v
   Fully Connected
          |
          v
       Softmax
          |
          v
   Predicted Class
```

Training techniques:

- Cross Entropy Loss.
- Adam Optimizer.
- Batch Normalization.
- Dropout.
- Data Augmentation.
- Early Stopping.

Optional extensions include transfer learning with ResNet18 and MobileNetV2.

### 5.4. Object Detection – YOLO

YOLO is used to detect traffic signs in complex road scenes.

Unlike SVC and CNN classification, YOLO predicts both object locations and categories.

**Detection pipeline:**

```text
Input Image
     |
     v
YOLO Backbone
     |
     v
Feature Extraction
     |
     v
YOLO Neck
     |
     v
Feature Fusion
     |
     v
Detection Head
     |
     v
Bounding Boxes
+ Class Predictions
+ Confidence Scores
     |
     v
Non-Maximum Suppression
     |
     v
Final Detections
```

The project uses the Ultralytics YOLO framework.

Potential experiments:

- YOLO nano.
- YOLO small.
- YOLO medium.

The final model selection will consider the trade-off between detection accuracy and inference speed.

### 5.5. Video Processing

OpenCV is used to process input videos frame by frame.

Main operations:

- Video reading using `cv2.VideoCapture`.
- Frame extraction.
- Frame resizing.
- Object detection using YOLO.
- Bounding box visualization.
- Class label and confidence score rendering.
- Video writing using `cv2.VideoWriter`.

Optional object tracking can be integrated to maintain object IDs across consecutive frames.

---

## 6. Model Evaluation

Model performance is evaluated through two separate experimental groups because classification and object detection are different tasks.

### 6.1. Classification Evaluation

SVC and CNN are evaluated using the same classification test dataset.

| Metric | Description |
|---|---|
| Accuracy | Overall classification correctness |
| Precision | Proportion of correct positive predictions |
| Recall | Proportion of actual positive samples correctly identified |
| F1-score | Harmonic mean of precision and recall |
| Training Time | Time required to train the model |
| Inference Time | Average prediction time per image |
| Model Size | Storage required for model weights |

### 6.2. Object Detection Evaluation

YOLO models are evaluated using detection-specific metrics.

| Metric | Description |
|---|---|
| Precision | Detection prediction accuracy |
| Recall | Ability to detect actual objects |
| mAP@50 | Mean Average Precision at IoU 0.50 |
| mAP@50-95 | Mean Average Precision across IoU thresholds |
| Inference Time | Average processing time per image |
| FPS | Number of frames processed per second |
| Model Size | Storage required for model weights |

### 6.3. Video Performance Evaluation

The video processing pipeline is evaluated using:

- Total video processing time.
- Average FPS.
- Number of detected traffic signs.
- False positive detections.
- Missed detections.
- Performance on small traffic signs.
- Performance under different lighting conditions.

All experiments should be conducted under documented hardware and software configurations.

---

## 7. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Image Processing | OpenCV |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Traditional Machine Learning | Scikit-learn |
| Feature Extraction | Scikit-image |
| Deep Learning | PyTorch |
| Object Detection | Ultralytics YOLO |
| Video Processing | OpenCV |
| Backend (Planned) | FastAPI |
| Frontend (Planned) | React |
| Testing | Pytest |
| Version Control | Git, GitHub |

---

## 8. Project Structure

The repository is organized into separate modules to improve maintainability, readability, and scalability.

```text
project_1_CV/
│
├── dataset/
│   ├── raw/
│   ├── cropped/
│   ├── split_dataset/
│   ├── classes.txt
│   ├── classes_en.txt
│   ├── classes_vie.txt
│   └── data.yaml
│
├── docs/
│   ├── ROADMAP.md
│   ├── DATASET.md
│   ├── METHODOLOGY.md
│   ├── ARCHITECTURE.md
│   ├── EXPERIMENTS.md
│   ├── RESULTS.md
│   ├── TESTING.md
│   └── USAGE.md
│
├── examples/
│
├── src/
│   ├── inference/
│   │
│   ├── traditional_ml/
│   │   ├── train_svm.py
│   │   ├── preprocessing.py
│   │   ├── svm_classifier.py
│   │   └── detector.py
│   │
│   ├── models/
│   │   ├── train_cnn.py
│   │   └── train_yolo.py
│   │
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── crop_dataset.py
│   │   └── preprocessing.py
│   │
│   └── video/
│
├── tests/
│   ├── fixtures/
│   ├── conftest.py
│   ├── test_preprocessing.py
│   ├── test_svm.py
│   ├── test_cnn.py
│   ├── test_yolo.py
│   └── test_video.py
│
├── weights/
│
├── outputs/
│
├── README.md
├── CONTRIBUTING.md
├── requirements.txt
└── .gitignore
```

Note: The structure above represents the planned organization of the project. Some directories and files may be added as development progresses.

### Main Directories

| Directory | Description |
|---|---|
| `dataset/` | Raw and processed datasets, labels, and class mappings |
| `docs/` | Project documentation |
| `examples/` | Example images and videos |
| `src/models/` | Model training scripts |
| `src/traditional_ml/` | Traditional ML preprocessing, SVM classification, and detection |
| `src/utils/` | Reusable preprocessing and utility functions |
| `src/inference/` | Model inference modules |
| `src/video/` | Video processing modules |
| `tests/` | Automated tests |
| `weights/` | Trained model weights |
| `outputs/` | Generated images, videos, and results |

Large datasets, trained weights, and generated videos should not be committed directly to GitHub unless necessary. Use `.gitignore`, Git LFS, or external storage when appropriate.

---

## 9. Installation

### 9.1. Clone the Repository

```bash
git clone <repository-url>
cd project_1_CV
```

### 9.2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 9.3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 9.4. Verify Installation

```bash
python --version
pip list
```

For GPU-based Deep Learning, install a PyTorch version compatible with your CUDA environment. Refer to the official PyTorch installation guide:

https://pytorch.org/get-started/locally/

---

## 10. Usage

The following commands illustrate the intended workflow. Script arguments should be adjusted according to the implemented command-line interfaces.

### 10.1. Dataset Preprocessing

```bash
python src/utils/crop_dataset.py
```

### 10.2. Train SVC

```bash
python src/traditional_ml/train_svm.py --mode pilot --version v2
```

The command delegates training to the existing Stage 4 pipeline and exports the
candidate SVM, class mapping, and preprocessing settings as a versioned bundle
under `models/traditional_ml/svm/`. A bundle is never overwritten; use a new
version for each later training run. To package the already saved Stage 4 pilot
model into `v1` without training again:

```bash
python src/traditional_ml/train_svm.py --mode pilot --version v1 --export-existing
```

The reusable inference components are in `src/traditional_ml/`. The historical
Stage 4–6 scripts and their original artifacts remain under their existing
paths for reproducibility.

### 10.3. Train CNN

```bash
python src/models/train_cnn.py
```

### 10.4. Train YOLO

```bash
python src/models/train_yolo.py
```

### 10.5. Run Image Inference

```bash
python src/inference/predict.py --source examples/sample.jpg
```

### 10.6. Run Video Recognition

```bash
python src/video/process_video.py \
    --source examples/sample_video.mp4 \
    --output outputs/result.mp4
```

Note: Inference and video commands are planned interfaces. Their exact usage will be updated when the corresponding modules are implemented.

---

## 11. Testing

The project uses Pytest to verify the correctness of individual modules and the overall processing pipeline.

Testing categories:

- Dataset validation.
- Image preprocessing tests.
- SVC prediction tests.
- CNN prediction tests.
- YOLO detection tests.
- Video processing tests.
- API integration tests (when the web application is implemented).

Run all tests:

```bash
pytest tests/ -v
```

Generate a test coverage report:

```bash
pip install pytest-cov

pytest tests/ --cov=src --cov-report=html
```

Detailed testing procedures are documented in `docs/TESTING.md`.

---

## 12. Development Roadmap

The project is developed through the following milestones:

| Phase | Tasks | Status |
|---|---|---|
| Phase 1 | Dataset exploration and analysis | In Progress |
| Phase 2 | Image preprocessing and augmentation | Planned |
| Phase 3 | Traditional image processing | Planned |
| Phase 4 | HOG + SVC classification | Planned |
| Phase 5 | CNN classification | Planned |
| Phase 6 | YOLO object detection | Planned |
| Phase 7 | Model benchmarking and comparison | Planned |
| Phase 8 | Video processing and recognition | Planned |
| Phase 9 | Web application development | Planned |
| Phase 10 | Testing and optimization | Planned |

---

## 13. Expected Outcomes

The expected outcomes of this project include:

1. A structured dataset of Vietnamese traffic signs.
2. An image preprocessing pipeline using traditional Computer Vision techniques.
3. A traditional Machine Learning classification model based on HOG and SVC.
4. A CNN-based traffic sign classification model.
5. A YOLO-based traffic sign detection model.
6. An experimental comparison of model accuracy and computational efficiency.
7. A video recognition pipeline capable of detecting traffic signs in traffic videos.
8. A web application for uploading videos and viewing detection results.

---

## 14. Limitations and Future Improvements

Potential limitations:

- Dataset size and class imbalance.
- Variations in lighting and weather conditions.
- Small or distant traffic signs.
- Motion blur caused by moving cameras.
- Differences between training images and real-world traffic scenes.
- Computational limitations during model training and video inference.

Future improvements:

- Expand the dataset with real-world Vietnamese traffic videos.
- Apply transfer learning and advanced data augmentation.
- Improve detection performance for small objects.
- Integrate ByteTrack or DeepSORT for object tracking.
- Optimize inference using ONNX or TensorRT.
- Deploy the web application for public demonstration.

---

## 15. References

- OpenCV Documentation: https://docs.opencv.org/
- Scikit-learn Documentation: https://scikit-learn.org/stable/
- PyTorch Documentation: https://pytorch.org/docs/stable/
- Ultralytics Documentation: https://docs.ultralytics.com/
- Albumentations Documentation: https://albumentations.ai/docs/
- Pytest Documentation: https://docs.pytest.org/

---

## 16. Contributors

| Name | Role |
|---|---|
| [Member 1] | [Responsibilities] |
| [Member 2] | [Responsibilities] |
| [Member 3] | [Responsibilities] |

---

**Project:** Vietnam Traffic Sign Recognition

**Domain:** Computer Vision / Machine Learning / Deep Learning

**Status:** Under Development
<!-- migrated-project-layout -->

## Repository layout

- `configs/`: repository paths and classical computer-vision settings.
- `data/raw/vietnam_traffic_sign/`: immutable source dataset.
- `data/interim/`: reproducible audit and classical-CV intermediate results.
- `data/processed/`: detection, classification, metadata, and flattened features.
- `models/`: inference-time configuration and model artifacts.
- `models/traditional_ml/svm/<version>/`: versioned SVM model, class mapping,
  preprocessing configuration, and metadata.
- `reports/`: audit, preprocessing, and classical-CV reports.
- `src/traffic_sign/`: importable project package.
- `scripts/maintenance/`: safe project maintenance utilities.
- `archive/`: legacy stage scripts retained for reference.
- `logs/`: local execution and migration logs.

Install the package in editable mode with `pip install -e .` to use the importable
modules under `src/`.
