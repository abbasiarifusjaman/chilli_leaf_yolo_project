
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import yaml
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
    },
    "YOLOv7": {
        "path": "models/yolov7/best.pt",
        "type": "detection",
    },
    "YOLOv8": {
        "path": "models/yolov8/best.pt",
        "type": "classification",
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

    if model_name == "YOLOv7":
        candidates.append(
            PROJECT_ROOT
            / "external"
            / "yolov7"
            / "runs"
            / "train"
            / "chilli_yolov7_proxy"
            / "weights"
            / "best.pt"
        )
        run_roots = [
            PROJECT_ROOT / "runs" / "train",
            PROJECT_ROOT / "external" / "yolov7" / "runs" / "train",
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
def load_model(model_name, path):

    if model_name == "YOLOv5":
        repo = PROJECT_ROOT / "external" / "yolov5"
        if not (repo / "models" / "common.py").is_file():
            raise FileNotFoundError(
                f"YOLOv5 repository not found at {repo}. "
                "Follow the setup instructions in README.md."
            )

        repo_path = str(repo)
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)

        from models.common import DetectMultiBackend
        from utils.augmentations import classify_transforms

        model = DetectMultiBackend(path, device=torch.device("cpu"))
        model.eval()
        return model, classify_transforms(224)

    return YOLO(path)


def predict_yolov5(model, transform, image):

    image_tensor = transform(np.asarray(image)).unsqueeze(0).to(model.device)

    with torch.inference_mode():
        logits = model(image_tensor)

    if isinstance(logits, (tuple, list)):
        logits = logits[0]

    probabilities = torch.softmax(logits, dim=1)[0].cpu()
    indices = torch.argsort(probabilities, descending=True)[:5].tolist()
    return [
        (model.names[index], float(probabilities[index]))
        for index in indices
    ]


def predict_yolov7(weights, image):

    repo = PROJECT_ROOT / "external" / "yolov7"
    detector = repo / "detect.py"
    if not detector.is_file():
        raise FileNotFoundError(
            f"YOLOv7 repository not found at {repo}. "
            "Follow the setup instructions in README.md."
        )

    with tempfile.TemporaryDirectory(prefix="chilli_yolov7_") as temp_dir:
        temp_path = Path(temp_dir)
        image_path = temp_path / "upload.jpg"
        output_dir = temp_path / "results"
        image.save(image_path, format="JPEG")

        command = [
            sys.executable,
            str(detector),
            "--weights", str(weights),
            "--source", str(image_path),
            "--img-size", "416",
            "--device", "cpu",
            "--nosave",
            "--save-txt",
            "--save-conf",
            "--no-trace",
            "--project", str(output_dir),
            "--name", "predict",
            "--exist-ok",
        ]
        result = subprocess.run(
            command,
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=180,
        )
        if result.returncode:
            details = result.stderr.strip() or result.stdout.strip()
            raise RuntimeError(
                f"YOLOv7 inference failed with exit code "
                f"{result.returncode}: {details}"
            )

        labels_path = output_dir / "predict" / "labels" / "upload.txt"
        if not labels_path.is_file():
            return []

        with (PROJECT_ROOT / "dataset_yolov7" / "data.yaml").open(
            encoding="utf-8"
        ) as data_file:
            names = yaml.safe_load(data_file)["names"]

        class_scores = {}
        for line in labels_path.read_text(encoding="utf-8").splitlines():
            values = line.split()
            class_id = int(values[0])
            confidence = float(values[-1])
            class_name = names[class_id]
            class_scores[class_name] = max(
                class_scores.get(class_name, 0.0),
                confidence,
            )

        return sorted(
            class_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )[:5]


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
            "YOLOv7 is not trained in this project yet. Train the "
            "proxy detector below to enable it. It predicts the folder "
            "class from a full-image box; it does not localize lesions."
        )

        st.code(
            "Expected location: "
            "external/yolov7/runs/train/chilli_yolov7_proxy/weights/best.pt"
        )
        st.code(
            "python scripts/prepare_yolov7_proxy.py "
            "--source dataset --output dataset_yolov7\n"
            "python scripts/train_yolov7_proxy.py "
            "--repo external/yolov7 --data dataset_yolov7/data.yaml "
            "--epochs 30 --img 416 --batch 4"
        )

    st.stop()


# ==========================================
# LOAD MODEL
# ==========================================

try:

    if selected_model == "YOLOv7":
        model = None
    else:
        model = load_model(selected_model, str(WEIGHTS))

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
        width="stretch"
    )

    if st.button(
        "Predict Disease",
        type="primary",
        width="stretch"
    ):

        with st.spinner(
            f"Analysing image using {selected_model} on CPU..."
        ):

            try:

                if selected_model == "YOLOv5":
                    predictions = predict_yolov5(model[0], model[1], image)
                elif selected_model == "YOLOv7":
                    predictions = predict_yolov7(WEIGHTS, image)
                else:
                    result = model.predict(
                        image,
                        device="cpu",
                        verbose=False
                    )[0]

                    if result.probs is None:
                        st.error(
                            "This checkpoint is not a classification model."
                        )
                        st.stop()

                    probs = result.probs
                    predictions = [
                        (
                            result.names[int(index)],
                            float(probs.data[int(index)]),
                        )
                        for index in probs.top5
                    ]

            except Exception as exc:

                st.error(f"Prediction failed: {exc}")
                st.stop()

        if not predictions:

            st.warning("YOLOv7 did not detect a class in this image.")

        else:

            label, confidence = predictions[0]

            st.success("Disease Prediction Completed!")

            st.subheader(
                f"Prediction: {label.replace('_', ' ')}"
            )

            st.metric(
                "Detection Confidence" if selected_model == "YOLOv7"
                else "Model Confidence",
                f"{confidence * 100:.2f}%"
            )

            st.subheader("Top 5 Predictions")

            top_predictions = []

            for class_name, class_confidence in predictions:
                top_predictions.append({
                    "Class": class_name.replace("_", " "),
                    "Confidence": f"{class_confidence * 100:.2f}%"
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
