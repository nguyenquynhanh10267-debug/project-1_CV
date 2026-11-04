# Dataset Documentation

## 1. Overview

This document describes the dataset organization, data characteristics, annotation format, data quality analysis, and preprocessing strategy used in the **Vietnam Traffic Sign Recognition** project.

The dataset is used to develop and evaluate Computer Vision models for Vietnamese traffic sign classification and object detection.

The project explores three main approaches:

- **Traditional Machine Learning:** HOG feature extraction combined with Support Vector Classifier (SVC).
- **Deep Learning:** Convolutional Neural Network (CNN) for image classification.
- **Object Detection:** YOLO for detecting and classifying traffic signs in road scenes.

A consistent and well-organized dataset is essential to ensure reliable model training and meaningful performance comparisons.

---

## 2. Dataset Source

### 2.1. Original Dataset

The project uses the Vietnam Traffic Sign dataset obtained from Kaggle.

| Attribute | Description |
|---|---|
| Dataset Name | Vietnam Traffic Sign |
| Source | Kaggle |
| Dataset URL | [TO BE UPDATED] |
| Data Type | Image data |
| Domain | Vietnamese Traffic Signs |
| Number of Classes | [TO BE UPDATED] |
| Total Number of Images | [TO BE UPDATED] |
| Image Formats | [TO BE UPDATED] |
| Annotation Format | [TO BE UPDATED] |
| License | [TO BE UPDATED] |

**Note:** The dataset source, license, image statistics, and annotation format should be verified from the original Kaggle page and downloaded files.

### 2.2. Dataset Purpose

The dataset serves three purposes:

1. Training classification models to recognize different categories of Vietnamese traffic signs.
2. Training object detection models to locate and classify traffic signs in images containing road scenes.
3. Evaluating model performance under different experimental conditions.

The suitability of the dataset for each task depends on its annotation format.

| Task | Required Data |
|---|---|
| SVC Classification | Cropped traffic sign images + class labels |
| CNN Classification | Traffic sign images + class labels |
| YOLO Detection | Full images + bounding boxes + class labels |
| Video Recognition | Video frames containing traffic signs |

**Important:** Classification labels alone are insufficient for training a standard YOLO object detection model. Bounding box annotations are required to identify object locations.

---

## 3. Dataset Organization

The dataset is organized into raw and processed data to separate original images from intermediate and model-ready data.

### 3.1. Directory Structure

```text
dataset/
│
├── cropped/
│
├── raw/
│   ├── images/
│   └── labels/
│
├── split_dataset/
│
├── classes.txt
├── classes_en.txt
├── classes_vie.txt
└── data.yaml
```

The directory structure is designed to support both classification and object detection workflows.

### 3.2. Directory Description

| Directory / File | Description |
|---|---|
| `raw/` | Original dataset files before preprocessing |
| `raw/images/` | Original traffic sign images |
| `raw/labels/` | Original annotation files, if provided |
| `cropped/` | Cropped traffic sign images extracted from original images |
| `split_dataset/` | Dataset divided into training, validation, and testing sets |
| `classes.txt` | Class names or class mapping |
| `classes_en.txt` | English traffic sign class names |
| `classes_vie.txt` | Vietnamese traffic sign class names |
| `data.yaml` | YOLO dataset configuration |

The exact contents of each directory should follow the actual dataset files and preprocessing pipeline.

---

## 4. Class Information

The dataset contains multiple categories of Vietnamese traffic signs.

Each traffic sign category is assigned a unique class ID.

### 4.1. Class Mapping

The project maintains class mappings in three files:

- `classes.txt`: Main class list.
- `classes_en.txt`: English class names.
- `classes_vie.txt`: Vietnamese class names.

These files are used to maintain consistent class identification across data preprocessing, model training, inference, and result visualization.

### 4.2. Class Mapping Requirements

The following rules should be maintained:

1. Each class must have a unique numeric ID.
2. Class IDs must start from 0 when using YOLO.
3. Class IDs must remain consistent across all dataset splits.
4. English and Vietnamese class names must refer to the same class ID.
5. The order of class names in `data.yaml` must match the annotation class IDs.

Example:

| Class ID | English Name | Vietnamese Name |
|---:|---|---|
| 0 | [Class 0] | [Tên biển báo 0] |
| 1 | [Class 1] | [Tên biển báo 1] |
| 2 | [Class 2] | [Tên biển báo 2] |
| ... | ... | ... |

*Replace the example entries with the actual class mapping.*

---

## 5. Data Exploration and Analysis

Before training models, Exploratory Data Analysis (EDA) is performed to understand dataset characteristics and identify potential data quality issues.

### 5.1. Dataset Statistics

The following information should be collected:

| Metric | Description | Result |
|---|---|---|
| Total images | Total number of images | [TO BE UPDATED] |
| Number of classes | Total traffic sign categories | [TO BE UPDATED] |
| Minimum image size | Smallest image dimensions | [TO BE UPDATED] |
| Maximum image size | Largest image dimensions | [TO BE UPDATED] |
| Average image size | Average image dimensions | [TO BE UPDATED] |
| Image formats | JPG, JPEG, PNG, etc. | [TO BE UPDATED] |
| Corrupted images | Number of unreadable images | [TO BE UPDATED] |
| Duplicate images | Number of duplicated images | [TO BE UPDATED] |

### 5.2. Class Distribution

Class distribution analysis is performed to identify imbalanced categories.

The number of images belonging to each class should be calculated and visualized using:

- Pandas for statistical analysis.
- Matplotlib for bar charts.
- Seaborn for distribution visualization.

The following analysis should be performed:

1. Count the number of images per class.
2. Identify the most frequent class.
3. Identify the least frequent class.
4. Calculate the imbalance ratio.
5. Visualize the class distribution.

**Expected output:**

- Class distribution table.
- Class distribution bar chart.
- Identification of underrepresented classes.

### 5.3. Image Visualization

Random samples from each class should be visualized to understand the visual characteristics of traffic signs.

The analysis should consider:

- Shape and color differences.
- Image resolution.
- Lighting conditions.
- Rotation and perspective variations.
- Blur and noise.
- Background complexity.

**Expected output:**

A collection of representative images from different traffic sign categories.

### 5.4. Data Quality Analysis

The dataset should be checked for:

| Issue | Description | Handling Strategy |
|---|---|---|
| Corrupted images | Images that cannot be opened | Remove or investigate |
| Duplicate images | Repeated image files | Identify and remove duplicates |
| Missing labels | Images without corresponding labels | Verify and correct annotations |
| Invalid labels | Labels outside the valid class range | Correct or remove |
| Class imbalance | Unequal samples across categories | Apply suitable augmentation or class weighting |
| Incorrect annotations | Wrong class or bounding box | Review and correct manually |
| Low-resolution images | Images with insufficient visual information | Analyze before filtering |

Data cleaning decisions should be documented to ensure reproducibility.

---

## 6. Data Preprocessing

Data preprocessing prepares raw images and annotations for model training.

The preprocessing pipeline differs depending on whether the task is classification or object detection.

### 6.1. Classification Preprocessing

Classification models require individual traffic sign images with corresponding class labels.

The pipeline consists of:

```text
Original Image
      |
      v
Image Validation
      |
      v
Image Cropping (if necessary)
      |
      v
Color Space Conversion
      |
      v
Image Resizing
      |
      v
Normalization
      |
      v
Data Augmentation
      |
      v
Training / Validation / Testing
```

#### 6.1.1. Image Cropping

Traffic sign regions are extracted from original images when necessary.

The purpose is to create individual image samples containing traffic signs for classification.

Cropping should preserve sufficient visual information and avoid cutting off important parts of the sign.

#### 6.1.2. Image Resizing

Images are resized to fixed dimensions to ensure consistent model input.

Proposed configurations:

| Model | Input Size | Color Channels |
|---|---|---|
| HOG + SVC | 64 × 64 | Grayscale |
| CNN | 64 × 64 or 128 × 128 | RGB |

These are initial experimental configurations and may be adjusted based on validation performance.

#### 6.1.3. Normalization

Pixel values are normalized to improve model training stability.

For CNN, a common normalization method is:

\[
x_{norm} = \frac{x}{255}
\]

where:

- \(x\) is the original pixel value.
- \(x_{norm}\) is the normalized pixel value.

#### 6.1.4. Data Augmentation

Data augmentation increases training data diversity and improves model generalization.

Proposed techniques:

| Technique | Purpose |
|---|---|
| Rotation | Simulate different sign orientations |
| Translation | Simulate changes in object position |
| Brightness Adjustment | Simulate different lighting conditions |
| Contrast Adjustment | Improve robustness to illumination changes |
| Zoom | Simulate different object scales |
| Gaussian Noise | Improve noise tolerance |
| Motion Blur | Simulate camera movement |

Augmentation should only be applied to training data.

Transformations must preserve the semantic meaning of traffic signs. For example, horizontal flipping should not be applied indiscriminately because some traffic signs may have direction-dependent meanings.

### 6.2. Object Detection Preprocessing

YOLO requires images with bounding box annotations.

The preprocessing pipeline consists of:

```text
Original Image
      |
      v
Image and Annotation Validation
      |
      v
Bounding Box Verification
      |
      v
Annotation Conversion
      |
      v
Class ID Mapping
      |
      v
Dataset Splitting
      |
      v
YOLO Dataset Format
```

#### 6.2.1. Bounding Box Format

YOLO uses normalized bounding box coordinates.

Each object annotation contains:

```text
class_id x_center y_center width height
```

The coordinates are normalized relative to image width and height.

For an image of width \(W\) and height \(H\):

\[
x_{center} = \frac{x_1+x_2}{2W}
\]

\[
y_{center} = \frac{y_1+y_2}{2H}
\]

\[
width = \frac{x_2-x_1}{W}
\]

\[
height = \frac{y_2-y_1}{H}
\]

where:

- \(x_1, y_1\): Top-left bounding box coordinates.
- \(x_2, y_2\): Bottom-right bounding box coordinates.
- \(W, H\): Original image dimensions.

All normalized coordinates must be within the range [0, 1].

#### 6.2.2. YOLO Annotation Format

Example:

```text
0 0.512 0.438 0.125 0.180
1 0.735 0.621 0.090 0.120
```

Each line represents one detected object.

The first value is the class ID, followed by the normalized bounding box coordinates.

#### 6.2.3. YOLO Dataset Configuration

The `data.yaml` file defines dataset paths and class names.

Example:

```yaml
path: ./dataset/split_dataset

train: images/train
val: images/val
test: images/test

nc: 3

names:
  0: class_0
  1: class_1
  2: class_2
```

The values above are illustrative. The actual `nc`, class names, and paths must match the real dataset.

---

## 7. Dataset Splitting

The dataset is divided into three subsets:

| Subset | Percentage | Purpose |
|---|---:|---|
| Training | 70% | Model training |
| Validation | 15% | Hyperparameter tuning and model selection |
| Testing | 15% | Final model evaluation |

### 7.1. Classification Splitting

Stratified splitting is recommended to maintain similar class proportions across training, validation, and testing datasets.

This helps reduce the impact of class imbalance on evaluation.

### 7.2. Object Detection Splitting

For object detection, both images and their corresponding annotation files must be assigned to the same subset.

The following conditions must be satisfied:

- Every image must have a valid corresponding annotation file.
- Class IDs must be consistent across all subsets.
- Bounding box coordinates must be valid.
- No image should appear in more than one subset.

### 7.3. Data Leakage Prevention

Data leakage occurs when information from the training set unintentionally appears in the validation or test sets.

To reduce this risk:

1. Remove duplicate images before splitting.
2. Keep images from the same original source or recording sequence in the same split when applicable.
3. Apply augmentation only after splitting and only to training data.
4. Do not use test data for hyperparameter tuning.
5. Keep the final test set untouched until model evaluation.

---

## 8. Data Augmentation Strategy

Data augmentation is applied to improve robustness under real-world driving conditions.

The project focuses on the following variations:

- Different illumination conditions.
- Different camera angles.
- Small object rotations.
- Motion blur.
- Image noise.
- Scale variations.

The augmentation strategy should be evaluated experimentally to determine whether it improves validation performance.

For object detection, image transformations must also update bounding box coordinates correctly.

Recommended libraries:

- OpenCV.
- Albumentations.
- torchvision.transforms.

---

## 9. Dataset Validation

Before training, the prepared dataset should pass a set of validation checks.

### 9.1. Classification Validation

- [ ] All images can be opened successfully.
- [ ] All images have valid class labels.
- [ ] Class IDs are within the valid range.
- [ ] Images have valid dimensions.
- [ ] Training, validation, and test sets are separated.
- [ ] No duplicated images exist across different subsets.

### 9.2. Object Detection Validation

- [ ] Every image has a corresponding annotation file.
- [ ] Every annotation has five values per object.
- [ ] Class IDs are valid.
- [ ] Bounding box coordinates are normalized.
- [ ] Bounding box width and height are positive.
- [ ] Bounding boxes lie within image boundaries.
- [ ] Class mapping matches `data.yaml`.
- [ ] No data leakage exists between subsets.

### 9.3. Expected Outputs

After dataset validation, the following outputs should be available:

| Output | Description |
|---|---|
| Cleaned dataset | Valid images and annotations |
| Class mapping | Consistent class IDs and names |
| Dataset statistics | Image and class statistics |
| Class distribution chart | Distribution across classes |
| Split dataset | Training, validation, and test sets |
| YOLO configuration | `data.yaml` |
| Data validation report | Summary of detected data issues |

---

## 10. Dataset Limitations

Potential dataset limitations include:

1. **Class Imbalance:** Some traffic sign categories may have significantly fewer samples than others.
2. **Limited Environmental Diversity:** Images may not fully represent real-world conditions such as rain, fog, night scenes, and strong sunlight.
3. **Image Resolution:** Small or low-resolution traffic signs may be difficult to recognize.
4. **Annotation Quality:** Incorrect or inconsistent labels can negatively affect model training.
5. **Domain Gap:** The visual characteristics of Kaggle images may differ from traffic videos captured by real cameras.
6. **Limited Video Data:** Image datasets may not fully represent motion blur, changing perspectives, and temporal variations in real-world videos.

These limitations should be considered when interpreting model evaluation results.

---

## 11. Tools and Libraries

| Tool / Library | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Image processing and visualization |
| NumPy | Numerical operations |
| Pandas | Dataset analysis |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-image | HOG feature extraction |
| Scikit-learn | Classification and data splitting |
| PyTorch | Deep Learning |
| Albumentations | Data augmentation |
| Ultralytics | YOLO training and inference |

---

## 12. Reproducibility

To ensure reproducible experiments:

- Record dataset source and version.
- Keep class mappings consistent.
- Fix random seeds when splitting data and training models.
- Record preprocessing configurations.
- Document augmentation parameters.
- Store dataset split information.
- Record library and framework versions.
- Keep test data unchanged during model development.

All preprocessing scripts should be maintained in the `src/utils/` directory.

---

## 13. References

- Kaggle Dataset: [Insert dataset URL]
- OpenCV Documentation: https://docs.opencv.org/
- Scikit-learn Documentation: https://scikit-learn.org/stable/
- PyTorch Documentation: https://pytorch.org/docs/stable/
- Ultralytics YOLO Documentation: https://docs.ultralytics.com/
- Albumentations Documentation: https://albumentations.ai/docs/

---

**Project:** Vietnam Traffic Sign Recognition

**Document:** Dataset Documentation

**Last Updated:** [YYYY-MM-DD]

**Status:** Under Development