
## 1. Purpose

This document defines the coding standards, naming conventions, data handling rules, model development guidelines, and experiment management practices for the **Vietnam Traffic Sign Recognition** project.

The purpose is to maintain consistent, readable, reusable, and maintainable code throughout the development process.

These standards apply to all Python source code, data preprocessing scripts, model training modules, inference pipelines, video processing modules, and testing code.

### 1.1. Project Scope

The project focuses on Vietnamese traffic sign recognition using:

- Traditional Image Processing.
- Histogram of Oriented Gradients (HOG).
- Support Vector Classifier (SVC).
- Convolutional Neural Network (CNN).
- You Only Look Once (YOLO).
- OpenCV-based video processing.
- Web application integration.

### 1.2. General Principles

All code should follow these principles:

1. **Readability:** Code should be easy to understand and maintain.
2. **Modularity:** Each module should have a clearly defined responsibility.
3. **Reusability:** Common operations should be implemented as reusable functions.
4. **Consistency:** Naming, formatting, and data handling should follow common conventions.
5. **Reproducibility:** Model training and evaluation should be reproducible.
6. **Maintainability:** Changes to one module should minimize impacts on other modules.

---

## 2. Programming Language and Development Environment

| Component | Standard |
|---|---|
| Programming Language | Python |
| Python Version | Python 3.10+ (recommended) |
| Code Style | PEP 8 |
| Image Processing | OpenCV |
| Numerical Computing | NumPy |
| Data Analysis | Pandas |
| Traditional ML | Scikit-learn |
| Deep Learning | PyTorch |
| Object Detection | Ultralytics YOLO |
| Testing | Pytest |
| Version Control | Git |

The project should use a virtual environment to isolate dependencies.

All required packages should be documented in `requirements.txt`.

Avoid installing unnecessary libraries or maintaining multiple packages that provide the same functionality without a clear reason.

---

## 3. Naming Conventions

Python naming should follow PEP 8 conventions.

### 3.1. File and Directory Names

Use lowercase letters and underscores (`snake_case`) for Python files and directories.

Examples:

```text
preprocessing.py
feature_extraction.py
train_svm.py
train_cnn.py
train_yolo.py
process_video.py
traffic_sign_detector.py
```

Directory names:

```text
preprocessing/
feature_extraction/
inference/
models/
video/
utils/
```

### 3.2. Variables and Functions

Use `snake_case` for variable and function names.

Examples:

```python
image_size = 64
batch_size = 32
learning_rate = 0.001

def preprocess_image(image):
    pass

def extract_hog_features(image):
    pass

def train_model(train_data, labels):
    pass

def predict_traffic_sign(image):
    pass
```

Function names should clearly describe their actions.

Prefer:

```python
def resize_image(image, target_size):
    pass
```

Avoid:

```python
def process(img, size):
    pass
```

### 3.3. Class Names

Use `PascalCase` for class names.

Examples:

```python
class TrafficSignClassifier:
    pass

class TrafficSignDetector:
    pass

class VideoProcessor:
    pass
```

### 3.4. Constants

Use uppercase letters with underscores for constants.

Examples:

```python
IMAGE_SIZE = 64
BATCH_SIZE = 32
RANDOM_SEED = 42
NUM_CLASSES = 10
CONFIDENCE_THRESHOLD = 0.5
```

### 3.5. Naming Summary

| Component | Convention | Example |
|---|---|---|
| File | snake_case | `preprocessing.py` |
| Directory | snake_case | `feature_extraction/` |
| Variable | snake_case | `image_size` |
| Function | snake_case | `extract_features()` |
| Class | PascalCase | `TrafficSignClassifier` |
| Constant | UPPER_CASE | `IMAGE_SIZE` |
| Test file | `test_*.py` | `test_preprocessing.py` |

---

## 4. Code Formatting and Structure

### 4.1. General Formatting

Follow PEP 8:

- Use 4 spaces for indentation.
- Avoid tabs.
- Keep lines preferably within 88 characters.
- Use blank lines to separate logical blocks.
- Add spaces around operators.
- Remove unused imports and variables.
- Avoid unnecessary nested conditions.

Example:

```python
def normalize_image(image):
    image = image.astype("float32")
    image = image / 255.0

    return image
```

### 4.2. Function Design

Each function should perform one main task.

Functions should:

- Have meaningful names.
- Accept explicit input arguments.
- Return clearly defined outputs.
- Avoid modifying global variables.
- Handle invalid inputs when necessary.

Prefer:

```python
def resize_image(image, target_size=(64, 64)):
    if image is None:
        raise ValueError("Input image cannot be None")

    resized_image = cv2.resize(image, target_size)

    return resized_image
```

Avoid implementing image reading, resizing, normalization, feature extraction, and model prediction in one large function.

### 4.3. Docstrings

All important functions and classes should have docstrings.

Use Google-style docstrings.

Example:

```python
def extract_hog_features(image):
    """
    Extract HOG features from a traffic sign image.

    Args:
        image (numpy.ndarray): Input traffic sign image.

    Returns:
        numpy.ndarray: Extracted HOG feature vector.
    """
    pass
```

### 4.4. Comments

Comments should explain why a particular operation is performed, especially when the logic is not obvious.

Avoid comments that simply repeat the code.

---

## 5. Image Processing Standards

Image processing is a fundamental component of this project. Consistent image handling is required to prevent unexpected differences between training and inference.

### 5.1. Color Space Convention

OpenCV reads color images in BGR format by default.

The following rules must be followed:

- Images loaded using `cv2.imread()` are treated as BGR.
- Convert BGR to RGB when a model or transformation requires RGB.
- Convert BGR to Grayscale when grayscale processing is required.
- Always document the expected color space of functions.

Example:

```python
image_bgr = cv2.imread(image_path)

if image_bgr is None:
    raise ValueError(f"Cannot read image: {image_path}")

image_rgb = cv2.cvtColor(
    image_bgr,
    cv2.COLOR_BGR2RGB
)
```

Do not assume that all models use the same color space.

### 5.2. Image Dimensions

Image dimensions should be explicitly defined for each model.

Initial configurations:

| Model | Input Size | Channels |
|---|---|---|
| HOG + SVC | 64 × 64 | 1 (Grayscale) |
| CNN | 64 × 64 or 128 × 128 | 3 (RGB) |
| YOLO | 640 × 640 (initial configuration) | 3 (RGB internally handled by framework) |

These values are experimental configurations, not mandatory fixed values.

The same preprocessing configuration must be applied during training and inference.

### 5.3. Pixel Value Range

The original image pixel range is generally:

\[
[0,255]
\]

Normalization for CNN may use:

\[
x_{normalized} = \frac{x}{255}
\]

The normalization method must be consistent between training and inference.

Do not normalize an image multiple times.

### 5.4. Image Resizing

Use OpenCV for image resizing when appropriate.

Example:

```python
resized_image = cv2.resize(
    image,
    (64, 64),
    interpolation=cv2.INTER_AREA
)
```

Choose interpolation according to the operation:

- `INTER_AREA`: Recommended for image downscaling.
- `INTER_LINEAR`: Suitable for general resizing and upscaling.
- `INTER_CUBIC`: Can be used for higher-quality upscaling.

### 5.5. Image Validation

Before processing an image, verify:

- The image is successfully loaded.
- The image has valid dimensions.
- The image has an expected number of channels.
- The image does not contain invalid numerical values.

---

## 6. Dataset and Label Standards

### 6.1. Dataset Organization

Dataset files should be separated according to their processing stages.

```text
dataset/
│
├── raw/
├── cropped/
├── split_dataset/
│   ├── train/
│   ├── val/
│   └── test/
│
├── classes.txt
├── classes_en.txt
├── classes_vie.txt
└── data.yaml
```

Rules:

- Original dataset files must remain unchanged.
- Processed images should be stored separately.
- Training, validation, and test data must be clearly separated.
- Dataset modifications should be performed through scripts whenever possible.
- Large datasets should not be duplicated unnecessarily.

### 6.2. Class ID Convention

Class IDs must start from 0 and remain consistent throughout the project.

Example:

| Class ID | Class Name |
|---:|---|
| 0 | Class 0 |
| 1 | Class 1 |
| 2 | Class 2 |

The actual class mapping must be defined in the dataset documentation.

All models must use the same semantic class mapping, even if their internal output representations differ.

### 6.3. Data Splitting

The initial dataset split is:

| Subset | Percentage |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

Use stratified splitting for classification tasks when applicable.

For object detection, ensure that each image and its corresponding annotation belong to the same subset.

Use a fixed random seed:

```python
RANDOM_SEED = 42
```

Do not use the test dataset for hyperparameter tuning or model selection.

### 6.4. Data Augmentation

Data augmentation should only be applied to training data.

Possible techniques:

- Rotation.
- Translation.
- Brightness adjustment.
- Contrast adjustment.
- Zoom.
- Gaussian noise.
- Motion blur.

All augmentation operations must preserve traffic sign semantics.

For object detection, bounding box coordinates must be transformed consistently with the corresponding images.

---

## 7. Model Development Standards

Each model should be developed in an independent module.

Training, inference, and evaluation logic should be separated whenever practical.

### 7.1. Model Input and Output Convention

| Model | Input | Output |
|---|---|---|
| SVC | HOG feature vector | Predicted class ID |
| CNN | Image tensor | Class probabilities and predicted class |
| YOLO | Image or video frame | Bounding boxes, class IDs, confidence scores |

The inference interface should be designed consistently so that models can be integrated into the same application.

### 7.2. SVC Standards

The SVC pipeline should follow:

```text
Input Image
    |
Preprocessing
    |
HOG Feature Extraction
    |
Feature Vector
    |
SVC Prediction
    |
Predicted Class
```

Rules:

- Use the same HOG configuration during training and inference.
- Save the fitted feature preprocessing configuration.
- Save the trained model using `joblib` or an appropriate serialization method.
- Record kernel type and hyperparameters.
- Evaluate using the same test split as other classification models.

### 7.3. CNN Standards

CNN development should follow:

- Separate model architecture from training logic.
- Define training parameters explicitly.
- Use a fixed random seed where applicable.
- Track training and validation loss.
- Track training and validation metrics.
- Save the best model checkpoint.
- Avoid using test data during training.

Recommended training parameters should be configurable:

```python
IMAGE_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
RANDOM_SEED = 42
```

These are initial values and should be tuned through experiments.

### 7.4. YOLO Standards

YOLO training and inference should follow the Ultralytics framework conventions.

Rules:

- Keep class IDs consistent with the dataset.
- Use a valid YOLO dataset configuration.
- Record the YOLO model variant.
- Record image size, batch size, epochs, and confidence threshold.
- Save the best checkpoint.
- Evaluate using mAP, precision, and recall.
- Validate bounding boxes before visualization.

Example configuration:

```python
YOLO_MODEL = "yolo11n.pt"
IMAGE_SIZE = 640
BATCH_SIZE = 16
EPOCHS = 100
CONFIDENCE_THRESHOLD = 0.5
```

The YOLO version and model variant must be selected and documented according to the actual experiment.

### 7.5. Model Weight Management

All trained model weights should be stored in:

```text
weights/
├── svm/
├── cnn/
└── yolo/
```

Suggested filenames:

```text
svm_model.joblib
cnn_best.pth
yolo_best.pt
```

Do not overwrite an important trained model without preserving the previous version or recording the experiment that produced it.

Large model weights should not be committed directly to GitHub unless necessary.

---

## 8. Video Processing Standards

The video processing module should use OpenCV.

### 8.1. Video Input

Before processing, verify:

- The input video exists.
- The video can be opened.
- The video has valid frame dimensions.
- The FPS value is valid.
- The video contains readable frames.

### 8.2. Frame Processing

The general pipeline:

```text
Input Video
    |
Video Capture
    |
Frame Extraction
    |
Object Detection
    |
Bounding Box Visualization
    |
Frame Writing
    |
Output Video
```

Each frame should be processed independently unless a tracking mechanism is used.

### 8.3. Video Output

The output video should preserve appropriate properties:

- Frame dimensions.
- Frame rate.
- Video duration, subject to processing and frame sampling.
- Consistent frame ordering.

Use a suitable codec supported by the environment.

The system must release video capture and writer resources after processing.

### 8.4. Performance Measurement

Video inference performance should be measured using:

- Total processing time.
- Average FPS.
- Average inference time per frame.
- Number of processed frames.

Distinguish model inference time from total video processing time, which also includes decoding, preprocessing, annotation, and encoding.

---

## 9. Experiment Management Standards

All experiments should be documented to ensure reproducibility.

### 9.1. Experiment Configuration

Each experiment should record:

| Parameter | Description |
|---|---|
| Experiment ID | Unique experiment identifier |
| Model | SVC, CNN, or YOLO |
| Dataset Version | Dataset version used |
| Dataset Split | Training, validation, and testing configuration |
| Random Seed | Random seed |
| Hyperparameters | Model training parameters |
| Hardware | CPU, GPU, and RAM |
| Software | Python and library versions |
| Training Time | Total training duration |
| Inference Time | Prediction duration |
| Evaluation Metrics | Accuracy, F1-score, mAP, FPS, etc. |

### 9.2. Experiment Naming

Use descriptive experiment names.

Examples:

```text
svc_hog_rbf_v1
cnn_baseline_v1
cnn_augmented_v1
yolo_n_baseline_v1
yolo_s_optimized_v1
```

### 9.3. Result Storage

Store experimental outputs separately from source code.

Suggested structure:

```text
experiments/
├── svc/
│   ├── svc_hog_rbf_v1/
│   └── svc_hog_linear_v1/
│
├── cnn/
│   ├── cnn_baseline_v1/
│   └── cnn_augmented_v1/
│
└── yolo/
    ├── yolo_n_baseline_v1/
    └── yolo_s_optimized_v1/
```

Each experiment should preserve relevant configurations, logs, metrics, and references to model weights.

---

## 10. Evaluation Standards

### 10.1. Classification Metrics

SVC and CNN should be evaluated using:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion Matrix.
- Training Time.
- Inference Time.

For imbalanced datasets, report macro-averaged precision, recall, and F1-score in addition to accuracy.

### 10.2. Object Detection Metrics

YOLO should be evaluated using:

- Precision.
- Recall.
- mAP@50.
- mAP@50-95.
- Inference Time.
- FPS.
- Model Size.

### 10.3. Fair Model Comparison

When comparing models:

1. Use consistent dataset splits where the tasks allow it.
2. Use the same hardware environment whenever possible.
3. Record all model configurations.
4. Distinguish classification and detection metrics.
5. Do not directly compare classification accuracy with detection mAP.
6. Clearly distinguish model-only inference time from end-to-end processing time.

---

## 11. Error Handling and Logging

### 11.1. Error Handling

Use exceptions to handle invalid inputs and unexpected conditions.

Example:

```python
def load_image(image_path):
    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(
            f"Unable to load image: {image_path}"
        )

    return image
```

Avoid silently ignoring errors.

### 11.2. Logging

Use Python's built-in `logging` module instead of relying entirely on `print()` statements.

Example:

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

logger.info("Starting model training")
logger.warning("Some images could not be loaded")
logger.error("Model checkpoint not found")
```

Logging levels:

| Level | Purpose |
|---|---|
| DEBUG | Detailed debugging information |
| INFO | Normal application events |
| WARNING | Unexpected but recoverable conditions |
| ERROR | Errors that prevent an operation |

---

## 12. Testing Standards

Use Pytest for automated testing.

Test files should follow the naming convention:

```text
test_<module_name>.py
```

Examples:

```text
tests/
├── test_data.py
├── test_preprocessing.py
├── test_svc.py
├── test_cnn.py
├── test_yolo.py
├── test_video.py
└── test_api.py
```

Testing requirements:

1. Test valid inputs.
2. Test invalid inputs.
3. Verify expected output shapes and data types.
4. Verify class IDs are within valid ranges.
5. Verify bounding box coordinates are valid.
6. Verify video output files can be generated.
7. Mock expensive model operations when appropriate.

Run tests:

```bash
pytest tests/ -v
```

Generate coverage:

```bash
pytest tests/ --cov=src --cov-report=html
```

---

## 13. Path and File Management

Use `pathlib` instead of hardcoding absolute paths.

Example:

```python
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = PROJECT_ROOT / "dataset"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
```

Rules:

- Avoid absolute paths tied to a specific computer.
- Use relative paths based on the project root.
- Check whether required files exist before accessing them.
- Do not mix raw data, processed data, model weights, and generated outputs.
- Use `.gitignore` to exclude unnecessary files.

---

## 14. Documentation Standards

Project documentation should be maintained in Markdown.

| File | Purpose |
|---|---|
| `README.md` | Project overview and introduction |
| `docs/ROADMAP.md` | Development plan |
| `docs/DATASET.md` | Dataset description and preparation |
| `docs/METHODOLOGY.md` | Image processing and model methods |
| `docs/ARCHITECTURE.md` | System architecture |
| `docs/EXPERIMENTS.md` | Experimental configurations |
| `docs/RESULTS.md` | Model evaluation results |
| `docs/TESTING.md` | Testing strategy |
| `docs/USAGE.md` | Instructions for running the application |
| `docs/CODING_STANDARDS.md` | Coding conventions |

Documentation should be updated whenever major changes are made to the code, dataset, model architecture, or experimental configuration.

---

## 15. Git and Version Control

Git is used to track source code and important project changes.

### 15.1. Commit Message Convention

Use the following format:

```text
<type>: <short description>
```

Common types:

| Type | Purpose |
|---|---|
| `feat` | Add a new feature |
| `fix` | Fix a bug |
| `refactor` | Improve code structure |
| `docs` | Update documentation |
| `test` | Add or update tests |
| `experiment` | Add or update experiments |
| `chore` | Maintenance tasks |

Examples:

```text
feat: add HOG feature extraction
feat: implement SVC classifier
feat: add YOLO video detection
fix: correct image color conversion
refactor: separate preprocessing module
test: add video processing tests
docs: update dataset documentation
```

### 15.2. Files to Exclude

The following files should generally not be committed:

- Virtual environments.
- Python cache files.
- Temporary files.
- Large raw datasets.
- Generated videos.
- Unnecessary model checkpoints.
- Local IDE configuration files.

Use `.gitignore` to manage these files.

---

## 16. Code Quality Checklist

Before considering a module complete, verify the following:

### General Code

- [ ] Names follow the naming conventions.
- [ ] Code follows PEP 8.
- [ ] Functions have clear responsibilities.
- [ ] Important functions have docstrings.
- [ ] No unnecessary hardcoded absolute paths.
- [ ] Errors are handled appropriately.

### Computer Vision

- [ ] Image color space is clearly defined.
- [ ] Image dimensions are consistent with model requirements.
- [ ] Normalization is consistent between training and inference.
- [ ] Class mapping is consistent.
- [ ] Data augmentation is applied only to training data.

### Model Development

- [ ] Model input and output are documented.
- [ ] Training configuration is recorded.
- [ ] Model weights are saved correctly.
- [ ] Evaluation metrics are calculated correctly.
- [ ] Experiments are reproducible.

### Video Processing

- [ ] Invalid video inputs are handled.
- [ ] Frame dimensions are checked.
- [ ] Video resources are released.
- [ ] Output video is verified.
- [ ] FPS and processing time are measured correctly.

### Testing and Documentation

- [ ] Relevant tests are implemented.
- [ ] Tests pass successfully.
- [ ] Documentation is updated.
- [ ] Important experimental results are recorded.

---

## 17. References

- PEP 8 – Python Style Guide: https://peps.python.org/pep-0008/
- Google Python Style Guide: https://google.github.io/styleguide/pyguide.html
- OpenCV Documentation: https://docs.opencv.org/
- Scikit-learn Documentation: https://scikit-learn.org/stable/
- PyTorch Documentation: https://pytorch.org/docs/stable/
- Ultralytics Documentation: https://docs.ultralytics.com/
- Pytest Documentation: https://docs.pytest.org/

---

**Project:** Vietnam Traffic Sign Recognition

**Document:** Coding Standards

**Version:** 1.0

**Status:** Active