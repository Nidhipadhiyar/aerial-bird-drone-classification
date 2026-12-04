# AeroVision AI — Aerial Bird & Drone Classification and Detection

A deep learning application that identifies birds and drones in aerial images using **MobileNetV2** for image classification and **YOLOv8n** for object detection.

The project combines two computer vision approaches in an interactive Streamlit application.

---

## Overview

AeroVision AI is designed to distinguish birds from drones in aerial images.

It uses two independently trained deep learning models:

- **Image Classification:** MobileNetV2 predicts whether the complete image contains a bird or a drone.
- **Object Detection:** YOLOv8n identifies and localizes individual birds and drones using bounding boxes.

The application also provides a combined analysis mode to compare the outputs of both models.

## Features

- Bird vs Drone image classification.
- Individual object detection and localization.
- Bounding boxes with confidence scores.
- Combined classification and detection analysis.
- Adjustable detection confidence and IoU thresholds.
- Detection summary with bird and drone counts.
- Downloadable annotated images.
- Interactive multi-page Streamlit interface.
- Model performance comparison and technical information.

## Application Modules

| Module | Model | Function |
|---|---|---|
| Dashboard | — | Project overview and performance summary |
| Full Analysis | MobileNetV2 + YOLOv8n | Runs both models on one image |
| Image Classification | MobileNetV2 | Predicts Bird or Drone |
| Object Detection | YOLOv8n | Detects and localizes objects |
| Model Information | — | Displays evaluation metrics and model details |

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow / Keras | Classification model development and inference |
| MobileNetV2 | Transfer-learning-based image classification |
| YOLOv8n | Object detection and localization |
| Ultralytics | YOLO training and inference |
| NumPy | Numerical operations and image preprocessing |
| Pandas | Detection results and tabular data |
| Pillow | Image loading and processing |
| Streamlit | Interactive web application |
| Matplotlib / Seaborn | Visualization and evaluation |
| Scikit-learn | Classification evaluation metrics |
| Google Colab | Model training using GPU acceleration |

## Model Performance

### 1. Image Classification

The classification models were evaluated on 215 held-out test images.

| Metric | Custom CNN | MobileNetV2 |
|---|---:|---:|
| Accuracy | 85.12% | **97.21%** |
| Precision | 85.13% | **97.44%** |
| Recall | 84.52% | **96.93%** |
| F1-score | 84.76% | **97.15%** |
| ROC-AUC | 93.56% | **99.83%** |
| Model size | 14.6 MB | 21.9 MB |
| Training time | 6.9 min | 3.4 min |

**Selected model: MobileNetV2**

MobileNetV2 achieved the strongest classification performance and is used as the application's primary classifier.

### 2. Object Detection

YOLOv8n was trained for 30 epochs and evaluated on 224 held-out test images.

| Metric | Test Performance |
|---|---:|
| Precision | 81.93% |
| Recall | 77.33% |
| mAP@50 | 81.25% |
| mAP@50-95 | 51.77% |

#### Class-wise Detection Performance

| Class | Precision | Recall | mAP@50 |
|---|---:|---:|---:|
| Bird | 76.4% | 67.8% | 72.7% |
| Drone | 87.4% | 86.8% | 89.8% |

The detector performs better on drones than birds in the test evaluation.

**Note:** Classification and detection metrics measure different tasks and should not be compared directly.

## Dataset

Two datasets were used for the project.

### Classification Dataset

| Split | Bird | Drone | Total |
|---|---:|---:|---:|
| Training | 1,414 | 1,248 | 2,662 |
| Validation | 217 | 225 | 442 |
| Testing | 121 | 94 | 215 |
| **Total** | **1,752** | **1,567** | **3,319** |

### Object Detection Dataset

| Split | Images |
|---|---:|
| Training | 2,728 |
| Validation | 448 |
| Testing | 224 |

The detection dataset contains YOLO-format bounding-box annotations for two classes:

- Class 0: Bird
- Class 1: Drone

The datasets are not included in this repository. They must be placed in the expected folder structure if you want to reproduce model training.

## Project Structure

```text
aerial-bird-drone-classification/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   ├── best_model.keras
│   ├── best_model_info.json
│   ├── custom_cnn.keras
│   ├── mobilenetv2.keras
│   └── yolov8n_best.pt
│
├── notebooks/
│   └── 01_Data_Exploration.ipynb
│
├── src/
│
├── classification_dataset/
│   ├── train/
│   ├── valid/
│   └── test/
│
├── object_detection_dataset/
│   ├── train/
│   ├── valid/
│   └── test/
│
├── report/
│   └── results/
│
```

*The datasets and generated result files may be stored locally rather than committed to GitHub.*

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Nidhipadhiyar/aerial-bird-drone-classification.git

cd aerial-bird-drone-classification
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Ensure model files are available

Place the trained model files inside the `models/` directory:

- `best_model.keras`
- `yolov8n_best.pt`

The application requires both models for full analysis.

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## How the Application Works

### Classification Workflow

1. Upload an aerial image.
2. Convert the image to RGB.
3. Resize it to 224 × 224 pixels.
4. Normalize pixel values to the range 0–1.
5. Pass the image to MobileNetV2.
6. Display the predicted class and class probabilities.

### Detection Workflow

1. Upload an aerial image.
2. Pass the image to YOLOv8n.
3. Predict object locations and classes.
4. Apply confidence and IoU thresholds.
5. Draw bounding boxes around detected objects.
6. Display object counts, confidence scores and annotated output.

## Screenshots

Application screenshots will be added in a future update.

## Limitations

- Performance depends on image quality, object size, distance and background conditions.
- Small or distant birds may be missed by the detector.
- Detection performance is lower for birds than for drones on the current test set.
- Evaluation results are based on the available datasets and may not generalize to every real-world environment.
- This project is an educational prototype and is not intended for safety-critical applications.

## Future Improvements

- Expand the training dataset with more diverse aerial images.
- Improve bird detection and recall.
- Experiment with larger YOLO architectures.
- Evaluate performance on additional real-world images.
- Explore model optimization for faster inference.

## Acknowledgements

This project demonstrates the application of deep learning and computer vision techniques for aerial image classification and object detection.

---

**Project:** AeroVision AI
**Domain:** Artificial Intelligence / Machine Learning / Computer Vision
**Models:** Custom CNN, MobileNetV2, YOLOv8n
**Interface:** Streamlit
