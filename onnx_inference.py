import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps


@lru_cache(maxsize=2)
def load_session(model_path: str) -> ort.InferenceSession:
    return ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])


def load_class_names(names_path: Path) -> list[str]:
    data = json.loads(names_path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        names = [data[key] for key in sorted(data, key=lambda key: int(key))]
    elif isinstance(data, list):
        names = data
    else:
        raise ValueError("Class metadata must be a JSON list or index-to-name object.")
    if not names or not all(isinstance(name, str) and name for name in names):
        raise ValueError("Class metadata must contain at least one non-empty class name.")
    return names


def preprocess_image(image: Image.Image, input_shape: list) -> np.ndarray:
    if len(input_shape) != 4:
        raise ValueError("The ONNX model must accept a four-dimensional NCHW input.")

    _, channels, height, width = input_shape
    if channels not in (3, "3", None):
        raise ValueError("The ONNX model must accept three-channel RGB images.")
    target_height = height if isinstance(height, int) else 224
    target_width = width if isinstance(width, int) else 224
    if target_height < 1 or target_width < 1:
        raise ValueError("The ONNX model input dimensions must be positive.")

    source = ImageOps.exif_transpose(image).convert("RGB")
    scale = max(target_width / source.width, target_height / source.height)
    resized_width = max(target_width, round(source.width * scale))
    resized_height = max(target_height, round(source.height * scale))
    source = source.resize((resized_width, resized_height), Image.Resampling.BILINEAR)
    left = (resized_width - target_width) // 2
    top = (resized_height - target_height) // 2
    source = source.crop((left, top, left + target_width, top + target_height))

    tensor = np.asarray(source, dtype=np.float32) / 255.0
    return np.expand_dims(np.transpose(tensor, (2, 0, 1)), axis=0)


def normalize_scores(raw_scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
    if scores.size == 0 or not np.isfinite(scores).all():
        raise ValueError("The ONNX model returned invalid prediction scores.")

    if np.all(scores >= 0) and np.all(scores <= 1) and np.isclose(scores.sum(), 1.0, atol=1e-3):
        return scores

    shifted = scores - scores.max()
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum()
