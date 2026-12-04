"""
AeroVision AI - Aerial Bird & Drone Classification and Detection
Streamlit application using MobileNetV2 and YOLOv8n.
"""

import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from ultralytics import YOLO


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AeroVision AI | Bird & Drone Analysis",
    page_icon="🛩️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent

CLASSIFICATION_MODEL_PATH = BASE_DIR / "models" / "best_model.keras"
YOLO_MODEL_PATH = BASE_DIR / "models" / "yolov8n_best.pt"

CLASSIFIER_NAME = "MobileNetV2"
CLASSIFIER_INPUT_SIZE = (224, 224)
CLASSIFIER_THRESHOLD = 0.5
LOW_CONFIDENCE = 0.75

DETECTOR_NAME = "YOLOv8n"
DETECTOR_IMGSZ = 640
DEFAULT_DETECTION_CONF = 0.25
DEFAULT_DETECTION_IOU = 0.70

MAX_IMAGE_SIDE = 4000


# =========================================================
# EVALUATION METRICS
# =========================================================

METRICS = {
    "classification": {
        "Custom CNN": {
            "Accuracy": 0.8512,
            "Precision": 0.8513,
            "Recall": 0.8452,
            "F1-score": 0.8476,
            "ROC-AUC": 0.9356,
            "Size (MB)": 14.6,
            "Training time (min)": 6.9,
        },
        "MobileNetV2": {
            "Accuracy": 0.9721,
            "Precision": 0.9744,
            "Recall": 0.9693,
            "F1-score": 0.9715,
            "ROC-AUC": 0.9983,
            "Size (MB)": 21.9,
            "Training time (min)": 3.4,
        },
    },
    "classification_test_images": 215,
    "detection": {
        "All classes": {
            "Precision": 0.8193,
            "Recall": 0.7733,
            "mAP@50": 0.8125,
            "mAP@50-95": 0.5177,
        },
        "Bird": {
            "Precision": 0.764,
            "Recall": 0.678,
            "mAP@50": 0.727,
            "mAP@50-95": 0.436,
        },
        "Drone": {
            "Precision": 0.874,
            "Recall": 0.868,
            "mAP@50": 0.898,
            "mAP@50-95": 0.599,
        },
    },
    "detection_test_images": 224,
}


def pct(value, digits=2):
    return f"{value * 100:.{digits}f}%"


# =========================================================
# CUSTOM THEME
# =========================================================

st.markdown(
    """
    <style>
    :root {
        --charcoal: #292D2B;
        --deep-green: #34483D;
        --sage: #A9B69A;
        --gold: #B69A60;
        --ivory: #F4F1E9;
        --white: #FFFFFF;
        --soft-grey: #E5E5DF;
        --text: #303632;
        --muted: #737B73;
    }

    .stApp {
        background: var(--ivory);
        color: var(--text);
    }

    .block-container {
        max-width: 1320px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, h4 {
        color: var(--charcoal) !important;
        font-weight: 700 !important;
    }

    p, label, .stMarkdown {
        color: #454D47;
    }

    [data-testid="stCaptionContainer"] {
        color: var(--muted);
    }

    /* ---------------- SIDEBAR ---------------- */

    [data-testid="stSidebar"] {
        background: var(--charcoal);
        border-right: 1px solid #465148;
    }

    [data-testid="stSidebar"] > div:first-child {
        background: var(--charcoal);
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span {
        color: #F4F1E9;
    }

    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #C3CBBF;
    }

    [data-testid="stSidebar"] hr {
        border-color: #536057;
        margin: 1rem 0;
    }

    /* Make every workspace navigation option identical in size. */
    [data-testid="stSidebar"] [role="radiogroup"] {
        display: flex;
        flex-direction: column;
        gap: 8px;
        width: 100%;
    }

    [data-testid="stSidebar"] [role="radiogroup"] > label {
        box-sizing: border-box !important;
        display: flex !important;
        align-items: center !important;
        width: 100% !important;
        min-width: 100% !important;
        max-width: 100% !important;
        min-height: 48px !important;
        height: 48px !important;
        padding: 0 13px !important;
        margin: 0 !important;
        border: 1px solid #465249 !important;
        border-radius: 9px !important;
        background: #343C36 !important;
        transition: background 0.18s ease, border-color 0.18s ease;
    }

    [data-testid="stSidebar"] [role="radiogroup"] > label:hover {
        background: #405448 !important;
        border-color: var(--sage) !important;
    }

    [data-testid="stSidebar"] [role="radiogroup"] > label p {
        margin: 0 !important;
        color: #F4F1E9 !important;
        font-size: 0.91rem !important;
        line-height: 1.2 !important;
    }

    [data-testid="stSidebar"] [role="radiogroup"] > label > div {
        align-items: center !important;
    }

    [data-testid="stSidebar"] [role="radiogroup"] input:checked + div {
        border-color: var(--gold) !important;
    }

    /* Dedicated system-status panel */
    .system-status {
        width: 100%;
        box-sizing: border-box;
        background: #343C36;
        border: 1px solid #536057;
        border-radius: 11px;
        padding: 13px 13px 10px 13px;
        margin-top: 5px;
        margin-bottom: 12px;
    }

    .system-status-title {
        color: #F4F1E9;
        font-size: 0.92rem;
        font-weight: 700;
        margin-bottom: 11px;
    }

    .status-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        padding: 7px 0;
        border-top: 1px solid #4A554D;
        font-size: 0.78rem;
    }

    .status-name {
        color: #E9EDE6;
        font-weight: 550;
    }

    .status-pill {
        border-radius: 20px;
        padding: 3px 8px;
        font-size: 0.69rem;
        font-weight: 750;
        white-space: nowrap;
    }

    .status-ready {
        background: #DCE8D8;
        color: #294936;
    }

    .status-missing {
        background: #F0E2C5;
        color: #654D20;
    }

    .sidebar-note {
        color: #C3CBBF;
        font-size: 0.77rem;
        line-height: 1.8;
    }

    /* ---------------- MAIN CONTENT ---------------- */

    .hero {
        background: linear-gradient(115deg, #292D2B 0%, #34483D 100%);
        border: 1px solid #46564A;
        border-radius: 17px;
        padding: 34px 36px;
        margin-bottom: 26px;
        box-shadow: 0 7px 20px rgba(41,45,43,0.10);
    }

    .hero-eyebrow {
        color: #C5AD79;
        font-size: 0.76rem;
        font-weight: 750;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 13px;
    }

    .hero h1 {
        color: #F4F1E9 !important;
        font-size: 2.25rem;
        line-height: 1.2;
        margin-bottom: 12px;
    }

    .hero p {
        color: #D6DCD3;
        font-size: 1rem;
        line-height: 1.7;
        max-width: 760px;
        margin-bottom: 0;
    }

    .hero-tag {
        display: inline-block;
        margin-top: 21px;
        background: #B69A60;
        color: #292D2B;
        border-radius: 5px;
        padding: 6px 11px;
        font-size: 0.73rem;
        font-weight: 750;
        letter-spacing: 0.7px;
    }

    .section-eyebrow {
        color: #75836F;
        font-size: 0.74rem;
        font-weight: 750;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin-bottom: 5px;
    }

    .info-card {
        background: #FFFFFF;
        border: 1px solid #E5E5DF;
        border-radius: 14px;
        padding: 21px;
        min-height: 165px;
        box-shadow: 0 3px 12px rgba(41,45,43,0.035);
    }

    .info-card h3 {
        margin-top: 0;
        margin-bottom: 10px;
        font-size: 1.15rem;
    }

    .info-card p {
        color: #737B73;
        line-height: 1.6;
    }

    .sage-panel {
        background: #E7EBE2;
        border: 1px solid #D3DCCB;
        border-radius: 12px;
        padding: 17px;
    }

    .gold-panel {
        background: #F0EBDD;
        border: 1px solid #E2D4B6;
        border-radius: 12px;
        padding: 17px;
    }

    /* ---------------- BUTTONS ---------------- */

    .stButton > button,
    .stDownloadButton > button {
        background: #34483D;
        color: #FFFFFF;
        border: 1px solid #34483D;
        border-radius: 9px;
        min-height: 44px;
        font-weight: 650;
        transition: 0.2s ease;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        background: #496454;
        color: #FFFFFF;
        border-color: #496454;
    }

    .stButton > button:focus,
    .stDownloadButton > button:focus {
        box-shadow: 0 0 0 2px #A9B69A;
        color: #FFFFFF;
    }

    /* ---------------- METRICS / INPUTS ---------------- */

    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E5E5DF;
        border-radius: 12px;
        padding: 17px 19px;
        box-shadow: 0 2px 8px rgba(41,45,43,0.035);
    }

    [data-testid="stMetricLabel"] {
        color: #737B73;
    }

    [data-testid="stMetricValue"] {
        color: #34483D;
        font-weight: 750;
    }

    [data-testid="stFileUploader"] {
        background: #FFFFFF;
        border: 1px dashed #A9B69A;
        border-radius: 12px;
        padding: 13px;
    }

    [data-testid="stImage"] img {
        border-radius: 11px;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #E5E5DF;
        border-radius: 10px;
        overflow: hidden;
    }

    [data-testid="stProgressBar"] > div > div {
        background: #71866E;
    }

    hr {
        border-color: #DFDFD7;
    }

    .app-footer {
        text-align: center;
        padding: 15px 5px 5px;
        color: #737B73;
        font-size: 0.82rem;
        line-height: 1.8;
    }

    .app-footer strong {
        color: #34483D;
    }


/* =========================================================
   GLOBAL PALETTE OVERRIDES — ALL FIVE PAGES
   ========================================================= */

/* INFO, SUCCESS, WARNING AND ERROR MESSAGES */

[data-testid="stAlert"] {
    border-radius: 10px !important;
    border: 1px solid #D3DCCB !important;
    color: #34483D !important;
}

[data-testid="stAlert"][kind="info"] {
    background: #E7EBE2 !important;
    border-left: 4px solid #71866E !important;
}

[data-testid="stAlert"][kind="success"] {
    background: #E3EBDD !important;
    border-left: 4px solid #526D55 !important;
}

[data-testid="stAlert"][kind="warning"] {
    background: #F0EBDD !important;
    border: 1px solid #E2D4B6 !important;
    border-left: 4px solid #B69A60 !important;
}

[data-testid="stAlert"][kind="error"] {
    background: #F1E5DF !important;
    border-left: 4px solid #A66F58 !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span {
    color: #34483D !important;
}

/* SLIDERS */

[data-testid="stSlider"] [data-baseweb="slider"] {
    margin-top: 5px;
}

[data-testid="stSlider"] [role="slider"] {
    background: #B69A60 !important;
    border: 2px solid #FFFFFF !important;
    box-shadow: 0 0 0 1px #B69A60 !important;
}

[data-testid="stSlider"] [data-baseweb="slider"] > div > div {
    background: #B69A60 !important;
}

[data-testid="stSlider"] [data-testid="stTickBar"] {
    background: #D9D5C9 !important;
}

[data-testid="stSlider"] label,
[data-testid="stSlider"] p {
    color: #454D47 !important;
}

/* INPUT FIELDS */

[data-baseweb="input"],
[data-baseweb="textarea"],
[data-baseweb="select"] > div {
    background: #FFFFFF !important;
    border-color: #C8D0C3 !important;
    border-radius: 8px !important;
}

[data-baseweb="input"]:focus-within,
[data-baseweb="textarea"]:focus-within,
[data-baseweb="select"]:focus-within {
    border-color: #71866E !important;
    box-shadow: 0 0 0 1px #71866E !important;
}

[data-baseweb="input"] input,
[data-baseweb="textarea"] textarea {
    color: #303632 !important;
}

/* FILE UPLOADER */

[data-testid="stFileUploader"] {
    background: #F9F7F1 !important;
    border: 1px dashed #A9B69A !important;
    border-radius: 12px !important;
}

[data-testid="stFileUploader"] section {
    background: transparent !important;
}

[data-testid="stFileUploader"] button {
    background: #34483D !important;
    color: #FFFFFF !important;
    border: 1px solid #34483D !important;
}

/* PRIMARY AND SECONDARY BUTTONS */

.stButton button[kind="primary"] {
    background: #34483D !important;
    color: #FFFFFF !important;
    border: 1px solid #34483D !important;
}

.stButton button[kind="primary"]:hover {
    background: #496454 !important;
    border-color: #496454 !important;
}

.stButton button[kind="secondary"] {
    background: #E7EBE2 !important;
    color: #34483D !important;
    border: 1px solid #A9B69A !important;
}

.stButton button[kind="secondary"]:hover {
    background: #DCE4D6 !important;
    border-color: #71866E !important;
}

/* TABS */

.stTabs [data-baseweb="tab-list"] {
    background: #E7EBE2 !important;
    border-radius: 9px !important;
    gap: 5px;
    padding: 5px;
}

.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: #526052 !important;
    border-radius: 7px !important;
}

.stTabs [aria-selected="true"] {
    background: #34483D !important;
    color: #FFFFFF !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    background: #B69A60 !important;
}

/* EXPANDERS */

[data-testid="stExpander"] {
    background: #F9F7F1 !important;
    border: 1px solid #D9DED4 !important;
    border-radius: 10px !important;
}

[data-testid="stExpander"] summary {
    color: #34483D !important;
}

/* DATA TABLES */

[data-testid="stDataFrame"] {
    background: #FFFFFF !important;
    border: 1px solid #D9DED4 !important;
    border-radius: 10px !important;
}

[data-testid="stDataFrame"] [role="columnheader"] {
    background: #34483D !important;
    color: #FFFFFF !important;
}

/* CHECKBOXES AND RADIO BUTTONS */

[data-testid="stCheckbox"] label,
[data-testid="stRadio"] label {
    color: #454D47 !important;
}

[data-testid="stCheckbox"] input:checked + div,
[data-testid="stRadio"] input:checked + div {
    background: #71866E !important;
    border-color: #71866E !important;
}

/* DOWNLOAD BUTTON */

.stDownloadButton button {
    background: #B69A60 !important;
    color: #292D2B !important;
    border: 1px solid #B69A60 !important;
}

.stDownloadButton button:hover {
    background: #C6AD79 !important;
    color: #292D2B !important;
}

/* HEADINGS AND DIVIDERS */

[data-testid="stSubheader"] {
    color: #34483D !important;
}

hr {
    border-color: #D9DED4 !important;
}

/* LINKS */

a {
    color: #526D55 !important;
}

a:hover {
    color: #987A43 !important;
}


/* =========================================================
   FIX: SYSTEM STATUS AND UPLOAD BUTTON TEXT VISIBILITY
   ========================================================= */

/* SYSTEM STATUS — AVAILABLE / MISSING */

[data-testid="stSidebar"] .system-status .status-pill {
    display: inline-block !important;
    font-weight: 800 !important;
    opacity: 1 !important;
}

[data-testid="stSidebar"] .system-status .status-ready {
    background: #DCE8D8 !important;
    color: #294936 !important;
}

[data-testid="stSidebar"] .system-status .status-missing {
    background: #F0E2C5 !important;
    color: #654D20 !important;
}

/* UPLOAD BUTTON — BROWSE FILES */

[data-testid="stFileUploader"] button,
[data-testid="stFileUploader"] button p,
[data-testid="stFileUploader"] button span {
    background-color: #34483D !important;
    color: #FFFFFF !important;
    opacity: 1 !important;
    font-weight: 700 !important;
}

[data-testid="stFileUploader"] button {
    border: 1px solid #34483D !important;
}

[data-testid="stFileUploader"] button:hover {
    background-color: #496454 !important;
    border-color: #496454 !important;
}

[data-testid="stFileUploader"] button:hover span,
[data-testid="stFileUploader"] button:hover p {
    color: #FFFFFF !important;
}


    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# MODEL LOADING
# =========================================================

@st.cache_resource(show_spinner="Loading MobileNetV2...")
def load_classifier():
    return tf.keras.models.load_model(
        CLASSIFICATION_MODEL_PATH,
        compile=False,
    )


@st.cache_resource(show_spinner="Loading YOLOv8n...")
def load_detector():
    return YOLO(str(YOLO_MODEL_PATH))


def models_ready(need_classifier=False, need_detector=False):
    ready = True

    if need_classifier and not CLASSIFICATION_MODEL_PATH.exists():
        st.error("Classification model not found: models/best_model.keras")
        ready = False

    if need_detector and not YOLO_MODEL_PATH.exists():
        st.error("Detection model not found: models/yolov8n_best.pt")
        ready = False

    return ready


# =========================================================
# CLASSIFICATION
# =========================================================

def classify(image, model):
    """Classify the full image as Bird or Drone.

    Preprocessing is kept consistent with the training pipeline:
    resize to 224x224, convert to float32, divide by 255.
    """

    pixels = np.asarray(
        image.convert("RGB"),
        dtype=np.float32,
    )

    resized = (
        tf.image.resize(
            pixels,
            CLASSIFIER_INPUT_SIZE,
        ).numpy() / 255.0
    )

    batch = np.expand_dims(resized, axis=0)

    drone_probability = float(
        model.predict(batch, verbose=0)[0][0]
    )
    bird_probability = 1.0 - drone_probability

    if drone_probability >= CLASSIFIER_THRESHOLD:
        label = "Drone"
        confidence = drone_probability
    else:
        label = "Bird"
        confidence = bird_probability

    return {
        "label": label,
        "confidence": confidence,
        "bird": bird_probability,
        "drone": drone_probability,
    }


# =========================================================
# OBJECT DETECTION
# =========================================================

def detect(image, model, confidence_threshold, iou_threshold):
    """Run YOLOv8n and return annotated image plus detections."""

    result = model.predict(
        source=image,
        conf=confidence_threshold,
        iou=iou_threshold,
        imgsz=DETECTOR_IMGSZ,
        verbose=False,
    )[0]

    annotated = np.ascontiguousarray(result.plot()[..., ::-1])
    detections = []

    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()

        detections.append({
            "Object": str(result.names[int(box.cls[0])]).title(),
            "Confidence": float(box.conf[0]) * 100,
            "Box (x1, y1, x2, y2)": (
                f"({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})"
            ),
        })

    return annotated, detections


def count_objects(detections):
    birds = sum(1 for item in detections if item["Object"] == "Bird")
    drones = sum(1 for item in detections if item["Object"] == "Drone")
    return birds, drones


def consistency_check(label, birds, drones):
    if birds + drones == 0:
        return (
            "warning",
            "The detector found no objects at this confidence level. "
            "Try lowering the detection threshold.",
        )

    if label == "Drone" and drones > 0 and birds == 0:
        return "success", "Both models agree: the image contains a drone."

    if label == "Bird" and birds > 0 and drones == 0:
        return "success", "Both models agree: the image contains bird(s)."

    return (
        "warning",
        f"The models disagree or the scene is mixed. Classifier: {label}; "
        f"detector: {birds} bird(s), {drones} drone(s). "
        "Manual review is recommended.",
    )


# =========================================================
# REUSABLE UI HELPERS
# =========================================================

def image_uploader(key):
    uploaded_file = st.file_uploader(
        "Upload an aerial image",
        type=["jpg", "jpeg", "png"],
        key=key,
        help="Supported formats: JPG, JPEG and PNG.",
    )

    if uploaded_file is None:
        return None

    try:
        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image).convert("RGB")
    except Exception:
        st.error("Unable to read this image. Please try another file.")
        return None

    if max(image.size) > MAX_IMAGE_SIDE:
        image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))

    st.caption(
        f"{uploaded_file.name}  |  "
        f"{image.size[0]} × {image.size[1]} px"
    )

    return image


def detection_settings(key_prefix):
    col1, col2 = st.columns(2)

    confidence = col1.slider(
        "Detection confidence",
        min_value=0.05,
        max_value=0.90,
        value=DEFAULT_DETECTION_CONF,
        step=0.05,
        key=f"{key_prefix}_conf",
        help="Higher values keep only more confident predictions.",
    )

    iou = col2.slider(
        "Overlap (NMS IoU)",
        min_value=0.30,
        max_value=0.90,
        value=DEFAULT_DETECTION_IOU,
        step=0.05,
        key=f"{key_prefix}_iou",
        help="Controls how overlapping bounding boxes are handled.",
    )

    return confidence, iou


def render_classification(result):
    if result["label"] == "Bird":
        st.success("🐦 Bird identified")
    else:
        st.success("🛸 Drone identified")

    st.metric("Prediction confidence", pct(result["confidence"]))

    if result["confidence"] < LOW_CONFIDENCE:
        st.warning(
            "Low confidence: the model is uncertain about this image. "
            "Treat the result with caution."
        )

    st.markdown("#### Class probabilities")

    st.write(f"🐦 Bird — {pct(result['bird'])}")
    st.progress(float(np.clip(result["bird"], 0, 1)))

    st.write(f"🛸 Drone — {pct(result['drone'])}")
    st.progress(float(np.clip(result["drone"], 0, 1)))

    st.caption(
        f"Model: {CLASSIFIER_NAME}  |  Input size: 224 × 224"
    )


def render_detection_summary(detections):
    birds, drones = count_objects(detections)

    col1, col2, col3 = st.columns(3)
    col1.metric("Total objects", len(detections))
    col2.metric("Birds", birds)
    col3.metric("Drones", drones)

    if not detections:
        st.warning(
            "No objects detected above the selected confidence threshold."
        )
        return

    st.markdown("#### Detection details")

    dataframe = pd.DataFrame(detections)

    st.dataframe(
        dataframe,
        width="stretch",
        hide_index=True,
        column_config={
            "Confidence": st.column_config.ProgressColumn(
                "Confidence",
                min_value=0,
                max_value=100,
                format="%.1f%%",
            ),
        },
    )


def download_button_for(annotated_image, key):
    buffer = io.BytesIO()
    Image.fromarray(annotated_image).save(buffer, format="PNG")

    st.download_button(
        label="Download annotated image",
        data=buffer.getvalue(),
        file_name="aerovision_detection_result.png",
        mime="image/png",
        key=key,
    )


def page_heading(eyebrow, title, description):
    st.markdown(
        f"""
        <div style="margin-bottom:22px;">
            <div class="section-eyebrow">{eyebrow}</div>
            <h1 style="margin-bottom:7px;">{title}</h1>
            <p style="color:#737B73; margin-top:0;">{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# DASHBOARD
# =========================================================

def page_dashboard():
    st.markdown(
        """
        <div class="hero">
            <div class="hero-eyebrow">
                AERO VISION / AI POWERED AERIAL ANALYSIS
            </div>
            <h1>Aerial Object Classification<br>&amp; Detection</h1>
            <p>
                Intelligent identification and localization of birds and
                drones using deep learning. Explore image classification,
                object detection, and combined model analysis in one place.
            </p>
            <span class="hero-tag">BIRD • DRONE • DEEP LEARNING</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-eyebrow">THE PROJECT</div>',
        unsafe_allow_html=True,
    )
    st.subheader("Two models. Two different capabilities.")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            <div class="info-card">
                <div style="color:#71866E;font-size:.75rem;font-weight:750;
                letter-spacing:1px;">MODULE 01</div>
                <h3>Image Classification</h3>
                <p>
                    MobileNetV2 examines the complete image and predicts
                    whether it contains a bird or a drone, with class
                    probabilities.
                </p>
                <strong style="color:#496454;">MODEL / MobileNetV2</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="info-card">
                <div style="color:#B69A60;font-size:.75rem;font-weight:750;
                letter-spacing:1px;">MODULE 02</div>
                <h3>Object Detection</h3>
                <p>
                    YOLOv8n locates individual birds and drones in an image
                    using bounding boxes and confidence scores.
                </p>
                <strong style="color:#987A43;">MODEL / YOLOv8n</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown(
        '<div class="section-eyebrow">TEST SET PERFORMANCE</div>',
        unsafe_allow_html=True,
    )
    st.subheader("Model performance at a glance")

    clf = METRICS["classification"]
    det = METRICS["detection"]["All classes"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MobileNetV2 accuracy", pct(clf["MobileNetV2"]["Accuracy"]))
    m2.metric("Custom CNN accuracy", pct(clf["Custom CNN"]["Accuracy"]))
    m3.metric("YOLOv8n mAP@50", pct(det["mAP@50"]))
    m4.metric("YOLOv8n precision", pct(det["Precision"]))

    st.markdown("---")
    st.markdown(
        '<div class="section-eyebrow">WORKFLOW</div>',
        unsafe_allow_html=True,
    )
    st.subheader("How it works")

    step1, step2, step3 = st.columns(3)

    with step1:
        st.markdown(
            """
            <div class="sage-panel">
                <h3>01 / Upload</h3>
                <p>Choose an aerial image in JPG, JPEG or PNG format.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with step2:
        st.markdown(
            """
            <div class="gold-panel">
                <h3>02 / Analyze</h3>
                <p>Run classification, detection, or both models together.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with step3:
        st.markdown(
            """
            <div class="sage-panel">
                <h3>03 / Review</h3>
                <p>Explore predictions, confidence scores and bounding boxes.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# =========================================================
# FULL ANALYSIS
# =========================================================

def page_full_analysis():
    page_heading(
        "COMBINED ANALYSIS",
        "Full Analysis",
        "Run both deep learning models on the same aerial image.",
    )

    st.info(
        "MobileNetV2 predicts the overall image class, while YOLOv8n "
        "identifies and localizes individual objects."
    )

    if not models_ready(need_classifier=True, need_detector=True):
        return

    image = image_uploader("full_upload")
    confidence, iou = detection_settings("full")

    if image is None:
        return

    if st.button(
        "Run Full Analysis",
        type="primary",
        use_container_width=True,
    ):
        try:
            with st.spinner("Running both AI models..."):
                classification = classify(image, load_classifier())
                annotated, detections = detect(
                    image,
                    load_detector(),
                    confidence,
                    iou,
                )

            st.session_state["full_result"] = {
                "classification": classification,
                "annotated": annotated,
                "detections": detections,
            }
            st.session_state["full_image"] = image

        except Exception as error:
            st.error(f"Analysis failed: {error}")
            return

    result = st.session_state.get("full_result")

    if result is None:
        st.caption("Upload an image and select Run Full Analysis.")
        return

    st.markdown("---")
    left, right = st.columns(2)

    with left:
        st.subheader("Classification result")
        render_classification(result["classification"])

    with right:
        st.subheader("Detection output")
        st.image(result["annotated"], width="stretch")

    st.markdown("---")
    birds, drones = count_objects(result["detections"])
    level, message = consistency_check(
        result["classification"]["label"],
        birds,
        drones,
    )

    st.subheader("Model agreement")
    if level == "success":
        st.success(message)
    else:
        st.warning(message)

    st.subheader("Detection summary")
    render_detection_summary(result["detections"])

    if result["detections"]:
        download_button_for(result["annotated"], "full_download")


# =========================================================
# IMAGE CLASSIFICATION PAGE
# =========================================================

def page_classification():
    page_heading(
        "MODULE 01",
        "Image Classification",
        "Classify an aerial image as a bird or drone using MobileNetV2.",
    )

    st.markdown(
        """
        <div class="sage-panel">
            <strong>How this module works</strong>
            <p>
                The classifier analyzes the complete image and predicts
                its most likely class. It also displays the probability
                of both classes.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not models_ready(need_classifier=True):
        return

    image = image_uploader("classification_upload")
    if image is None:
        return

    if st.button(
        "Classify Image",
        type="primary",
        use_container_width=True,
    ):
        try:
            with st.spinner("Classifying image..."):
                result = classify(image, load_classifier())

            st.session_state["classification_result"] = result
            st.session_state["classification_image"] = image

        except Exception as error:
            st.error(f"Classification failed: {error}")
            return

    result = st.session_state.get("classification_result")

    if result is None:
        st.caption("Select Classify Image to view the prediction.")
        return

    st.markdown("---")
    left, right = st.columns(2)

    with left:
        st.subheader("Uploaded image")
        st.image(image, width="stretch")

    with right:
        st.subheader("Classification result")
        render_classification(result)


# =========================================================
# OBJECT DETECTION PAGE
# =========================================================

def page_detection():
    page_heading(
        "MODULE 02",
        "Object Detection",
        "Detect and localize birds and drones using YOLOv8n.",
    )

    st.markdown(
        """
        <div class="gold-panel">
            <strong>How this module works</strong>
            <p>
                Unlike image classification, object detection finds
                individual objects and draws bounding boxes around them,
                along with confidence scores.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not models_ready(need_detector=True):
        return

    image = image_uploader("detection_upload")
    confidence, iou = detection_settings("detection")

    if image is None:
        return

    if st.button(
        "Detect Objects",
        type="primary",
        use_container_width=True,
    ):
        try:
            with st.spinner("Detecting aerial objects..."):
                annotated, detections = detect(
                    image,
                    load_detector(),
                    confidence,
                    iou,
                )

            st.session_state["detection_result"] = {
                "annotated": annotated,
                "detections": detections,
            }
            st.session_state["detection_image"] = image

        except Exception as error:
            st.error(f"Object detection failed: {error}")
            return

    result = st.session_state.get("detection_result")

    if result is None:
        st.caption("Select Detect Objects to view the results.")
        return

    st.markdown("---")
    original_col, result_col = st.columns(2)

    with original_col:
        st.subheader("Original image")
        st.image(image, width="stretch")

    with result_col:
        st.subheader("Detection output")
        st.image(result["annotated"], width="stretch")

    st.markdown("---")
    st.subheader("Detection summary")
    render_detection_summary(result["detections"])

    if result["detections"]:
        download_button_for(result["annotated"], "detection_download")

    st.caption(
        f"Model: {DETECTOR_NAME}  |  "
        f"Image size: {DETECTOR_IMGSZ} × {DETECTOR_IMGSZ}"
    )


# =========================================================
# MODEL INFORMATION PAGE
# =========================================================

def page_model_info():
    page_heading(
        "PROJECT DOCUMENTATION",
        "Model Information",
        "Technical configuration and evaluation of the trained models.",
    )

    st.markdown(
        '<div class="section-eyebrow">CLASSIFICATION</div>',
        unsafe_allow_html=True,
    )
    st.subheader("Custom CNN vs MobileNetV2")

    classification_rows = []

    for metric in ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]:
        classification_rows.append({
            "Metric": metric,
            "Custom CNN": pct(
                METRICS["classification"]["Custom CNN"][metric]
            ),
            "MobileNetV2": pct(
                METRICS["classification"]["MobileNetV2"][metric]
            ),
        })

    for metric, unit in [
        ("Size (MB)", " MB"),
        ("Training time (min)", " min"),
    ]:
        classification_rows.append({
            "Metric": metric,
            "Custom CNN": (
                f"{METRICS['classification']['Custom CNN'][metric]}{unit}"
            ),
            "MobileNetV2": (
                f"{METRICS['classification']['MobileNetV2'][metric]}{unit}"
            ),
        })

    st.dataframe(
        pd.DataFrame(classification_rows),
        width="stretch",
        hide_index=True,
    )

    st.success(
        "MobileNetV2 achieved the best classification performance "
        "and is used as the primary classifier."
    )

    st.caption(
        f"Evaluated on {METRICS['classification_test_images']} held-out "
        "test images. Precision, recall and F1 are macro-averaged."
    )

    st.markdown("---")
    st.markdown(
        '<div class="section-eyebrow">OBJECT DETECTION</div>',
        unsafe_allow_html=True,
    )
    st.subheader("YOLOv8n performance")

    detection_rows = []

    for metric in ["Precision", "Recall", "mAP@50", "mAP@50-95"]:
        detection_rows.append({
            "Metric": metric,
            **{
                name: pct(values[metric], 1)
                for name, values in METRICS["detection"].items()
            },
        })

    st.dataframe(
        pd.DataFrame(detection_rows),
        width="stretch",
        hide_index=True,
    )

    st.caption(
        f"Evaluated on {METRICS['detection_test_images']} held-out test images."
    )

    st.markdown("---")
    st.markdown(
        '<div class="section-eyebrow">TECHNICAL CONFIGURATION</div>',
        unsafe_allow_html=True,
    )
    st.subheader("Model architecture and setup")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            <div class="info-card">
                <h3>MobileNetV2</h3>
                <p><strong>Framework:</strong> TensorFlow / Keras</p>
                <p><strong>Approach:</strong> Transfer learning and fine-tuning</p>
                <p><strong>Input:</strong> 224 × 224 × 3</p>
                <p><strong>Preprocessing:</strong> Pixel values scaled to 0–1</p>
                <p><strong>Output:</strong> Sigmoid probability of Drone</p>
                <p><strong>Threshold:</strong> 0.5</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="info-card">
                <h3>YOLOv8n</h3>
                <p><strong>Framework:</strong> Ultralytics</p>
                <p><strong>Architecture:</strong> YOLOv8 Nano</p>
                <p><strong>Input:</strong> 640 × 640</p>
                <p><strong>Training epochs:</strong> 30</p>
                <p><strong>Classes:</strong> Bird and Drone</p>
                <p><strong>Output:</strong> Bounding boxes and confidence scores</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown(
        '<div class="section-eyebrow">MODEL LIMITATIONS</div>',
        unsafe_allow_html=True,
    )
    st.subheader("Things to keep in mind")

    bird_recall = pct(METRICS["detection"]["Bird"]["Recall"], 1)
    drone_recall = pct(METRICS["detection"]["Drone"]["Recall"], 1)

    st.markdown(
        f"""
        - The test sets are limited in size, so the reported metrics
          carry some uncertainty.
        - Birds are detected less reliably than drones: bird recall is
          **{bird_recall}**, compared with **{drone_recall}** for drones.
        - Small birds, flocks, image quality, distance and unfamiliar
          backgrounds may affect predictions.
        - The models were trained on a particular dataset and may perform
          differently on other cameras and environments.
        - This is an educational prototype, not a safety-critical system.
        """
    )


# =========================================================
# SIDEBAR: WORKSPACE + VISIBLE SYSTEM STATUS
# =========================================================

PAGES = {
    "Dashboard": page_dashboard,
    "Full Analysis": page_full_analysis,
    "Image Classification": page_classification,
    "Object Detection": page_detection,
    "Model Information": page_model_info,
}

with st.sidebar:
    st.markdown("# 🛩️ AeroVision AI")
    st.caption("Aerial Image Intelligence")
    st.divider()

    st.markdown(
        """
        <div style="color:#B69A60;font-size:.72rem;font-weight:750;
        letter-spacing:1.5px;margin-bottom:9px;">
            WORKSPACE
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Workspace navigation",
        list(PAGES.keys()),
        label_visibility="collapsed",
        key="workspace_navigation",
    )

    st.divider()

    classifier_exists = CLASSIFICATION_MODEL_PATH.exists()
    detector_exists = YOLO_MODEL_PATH.exists()

    classifier_status = (
        '<span class="status-pill status-ready">AVAILABLE</span>'
        if classifier_exists
        else '<span class="status-pill status-missing">MISSING</span>'
    )

    detector_status = (
        '<span class="status-pill status-ready">AVAILABLE</span>'
        if detector_exists
        else '<span class="status-pill status-missing">MISSING</span>'
    )

    st.markdown(
        f"""
        <div class="system-status">
            <div class="system-status-title">● System Status</div>
            <div class="status-row">
                <span class="status-name">MobileNetV2</span>
                {classifier_status}
            </div>
            <div class="status-row">
                <span class="status-name">YOLOv8n</span>
                {detector_status}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="sidebar-note">
            <strong style="color:#F4F1E9;">PROJECT</strong><br>
            Bird vs Drone Analysis<br>
            Deep Learning Prototype<br><br>
            <strong style="color:#F4F1E9;">TECHNOLOGIES</strong><br>
            TensorFlow<br>
            MobileNetV2<br>
            YOLOv8<br>
            Streamlit
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# PAGE ROUTING
# =========================================================

PAGES[page]()


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")
st.markdown(
    """
    <div class="app-footer">
        <strong>AeroVision AI</strong><br>
        Aerial Object Classification &amp; Detection<br>
        Powered by TensorFlow • MobileNetV2 • YOLOv8 • Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
