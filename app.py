
import os
from pathlib import Path

import streamlit as st
from PIL import Image
from ultralytics import YOLO


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Chilli Leaf Disease Detection",
    page_icon="🌶️",
    layout="centered"
)

st.title("🌶️ Chilli Leaf Disease Detection")
st.caption(
    "Deep Learning Based Chilli Leaf Disease Classification "
    "using YOLO Models"
)

PROJECT_ROOT = Path(__file__).resolve().parent


# ==========================================
# MODEL CONFIGURATION
# ==========================================

MODEL_CONFIG = {
    "YOLOv5": {
        "path": "models/yolov5/best.pt",
        "type": "classification",
        "framework": "YOLOv5"
    },
    "YOLOv7": {
        "path": "models/yolov7/best.pt",
        "type": "detection",
        "framework": "YOLOv7"
    },
    "YOLOv8": {
        "path": "models/yolov8/best.pt",
        "type": "classification",
        "framework": "Ultralytics"
    }
}


# ==========================================
# MODEL SELECTION
# ==========================================

st.subheader("Select Deep Learning Model")

selected_model = st.selectbox(
    "Choose a model",
    options=["YOLOv5", "YOLOv7", "YOLOv8"],
    index=2
)

config = MODEL_CONFIG[selected_model]

st.info(f"Selected Model: {selected_model}")


# ==========================================
# MODEL PATH RESOLUTION
# ==========================================

def resolve_model_path(model_name):

    config = MODEL_CONFIG[model_name]

    candidates = []

    configured = os.getenv("CHILLI_MODEL")

    if configured and model_name == "YOLOv8":
        candidates.append(Path(configured))

    candidates.append(
        PROJECT_ROOT / config["path"]
    )

    run_roots = []

    if model_name == "YOLOv8":
        candidates.append(PROJECT_ROOT / "models" / "best.pt")
        candidates.append(
            PROJECT_ROOT
            / "runs"
            / "classify"
            / "chilli_yolov8"
            / "weights"
            / "best.pt"
        )
        run_roots = [PROJECT_ROOT / "runs" / "classify"]

    if model_name == "YOLOv5":
        candidates.append(
            PROJECT_ROOT
            / "runs"
            / "train-cls"
            / "chilli_yolov5"
            / "weights"
            / "best.pt"
        )
        run_roots = [
            PROJECT_ROOT / "runs" / "train-cls",
            PROJECT_ROOT / "external" / "yolov5" / "runs" / "train-cls",
        ]

    for run_root in run_roots:
        if run_root.is_dir():
            candidates.extend(
                sorted(
                    run_root.glob("**/weights/best.pt"),
                    key=lambda path: path.stat().st_mtime,
                    reverse=True,
                )
            )

    for candidate in candidates:

        path = (
            candidate
            if candidate.is_absolute()
            else PROJECT_ROOT / candidate
        )

        if path.is_file():
            return path.resolve()

    return None


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model(path):

    return YOLO(path)


WEIGHTS = resolve_model_path(selected_model)


if WEIGHTS is None:

    st.warning(
        f"No {selected_model} checkpoint is available yet."
    )

    st.code(
        f"Expected location: {config['path']}"
    )

    if selected_model == "YOLOv8":

        st.info("Train YOLOv8 classification first.")

        st.code(
            "python scripts/train_yolov8.py "
            "--data dataset --epochs 30 --imgsz 224 --batch 4"
        )

    elif selected_model == "YOLOv5":

        st.info(
            "YOLOv5 has not been trained in this project yet. "
            "Train a classification model before using this option."
        )

    else:

        st.info(
            "YOLOv7 has not been trained in this project yet. "
            "It also requires a separate detection training and "
            "inference implementation."
        )

    st.stop()


# ==========================================
# YOLOV7 INFERENCE NOTICE
# ==========================================

if selected_model == "YOLOv7":

    st.warning(
        "YOLOv7 uses a separate detection inference pipeline. "
        "It cannot be loaded using the Ultralytics YOLO API "
        "as if it were a YOLOv8 classification model."
    )

    st.info(
        "Your current folder-based dataset and classification "
        "application are designed for classification. "
        "YOLOv7 detection requires bounding-box annotations."
    )

    st.stop()


# ==========================================
# LOAD CLASSIFICATION MODEL
# ==========================================

try:

    model = load_model(str(WEIGHTS))

except Exception as exc:

    st.error(
        f"Unable to load {selected_model} checkpoint."
    )

    st.caption(str(exc))

    st.stop()


# ==========================================
# IMAGE UPLOAD
# ==========================================

st.subheader("Upload Chilli Leaf Image")

file = st.file_uploader(
    "Choose chilli leaf image",
    type=["jpg", "jpeg", "png", "webp"]
)


# ==========================================
# DISEASE PREDICTION
# ==========================================

if file:

    image = Image.open(file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Chilli Leaf",
        use_container_width=True
    )

    if st.button(
        "Predict Disease",
        type="primary",
        use_container_width=True
    ):

        with st.spinner(
            f"Analysing image using {selected_model} on CPU..."
        ):

            try:

                result = model.predict(
                    image,
                    device="cpu",
                    verbose=False
                )[0]

            except Exception as exc:

                st.error(f"Prediction failed: {exc}")
                st.stop()

        # Check classification output

        if result.probs is None:

            st.error(
                "This checkpoint is not a classification model."
            )

        else:

            probs = result.probs

            idx = int(probs.top1)

            label = result.names[idx]

            conf = float(probs.top1conf)

            # Main prediction

            st.success("Disease Prediction Completed!")

            st.subheader(
                f"Prediction: {label.replace('_', ' ')}"
            )

            st.metric(
                "Model Confidence",
                f"{conf * 100:.2f}%"
            )

            # Top five predictions

            st.subheader("Top 5 Predictions")

            top_predictions = []

            for i in probs.top5:

                i = int(i)

                confidence = float(probs.data[i])

                class_name = (
                    result.names[i].replace("_", " ")
                )

                top_predictions.append({
                    "Class": class_name,
                    "Confidence": f"{confidence * 100:.2f}%"
                })

            st.table(top_predictions)

            st.caption(
                "AI screening result only. "
                "Confirm uncertain cases with an agricultural expert."
            )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Chilli Leaf Disease Detection | "
    "MCA Deep Learning Project | Python + YOLO"
)
