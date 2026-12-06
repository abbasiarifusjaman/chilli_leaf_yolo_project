# Chilli Leaf Disease Detection (6 Classes)

A research project for folder-based image classification with YOLOv5-cls and YOLOv8-cls, plus official YOLOv7 object detection when a genuine bounding-box dataset is available.

## Important methodology note
The supplied `dataset_raw/` and `dataset/` folders contain class labels only. They are valid for YOLOv5/YOLOv8 **image classification**, but they do not contain bounding boxes and cannot train an official YOLOv7 detector. Earlier versions of this project generated identical near-full-frame boxes from the class folders. Those files are left untouched for data preservation, but the app and current training scripts do not use them.

For YOLOv7, annotate real leaf/disease regions with CVAT or Label Studio and export standard YOLO detection labels. Do not compare detection mAP with image-classification accuracy.

## 1. Classes (folder names must match)

The original leaf dataset currently provides these six classes:

0. `Healthy_Leaf`
1. `Bacterial_Leaf_Spot`
2. `Cercospora_Leaf_Spot`
3. `Powdery_Mildew`
4. `Chilli_Leaf_Curl_Virus`
5. `Nutrient_Deficiency`

`White spot` is mapped to `Powdery_Mildew`, and `Nutrition Deficiency` is mapped to `Nutrient_Deficiency`.

## 2. Raw dataset structure

Put your existing class folders under `dataset_raw/`:

```text
dataset_raw/
├── Healthy_Leaf/
├── Bacterial_Leaf_Spot/
├── Cercospora_Leaf_Spot/
├── Powdery_Mildew/
├── Chilli_Leaf_Curl_Virus/
└── Nutrient_Deficiency/
```

The preparation script creates stratified `train/val/test` splits (default 70/20/10):

```text
dataset/
├── train/<class>/*.jpg
├── val/<class>/*.jpg
└── test/<class>/*.jpg
```

Do not put the infographic itself into the training folders. You need many real, correctly labelled leaf photographs per class. Avoid duplicates and near-duplicates across splits.

## 3. Windows setup (PowerShell)

Use the project's `.venv` for Streamlit, YOLOv5, and YOLOv8. Python 3.10-3.12 is supported; the main application was validated with Python 3.12. The legacy official YOLOv7 repository requires a separate Python 3.10 environment because it uses NumPy APIs removed in NumPy 1.24.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install CPU PyTorch first:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Then install project dependencies:

```powershell
pip install -r requirements-training.txt
```

For YOLOv5, clone its official repository:

```powershell
git clone https://github.com/ultralytics/yolov5.git external/yolov5
pip install -r external/yolov5/requirements.txt
```

If the official YOLOv7 repository is not already present:

```powershell
git clone https://github.com/WongKinYiu/yolov7.git external/yolov7
```

For official YOLOv7 training and inference, install Python 3.10 if needed:

```powershell
winget install --id Python.Python.3.10 --exact
```

Open a new PowerShell window and verify that the Python launcher sees it:

```powershell
py -0p
```

Create a separate environment. Install the official requirements first, then restore the tested legacy PyTorch and NumPy versions because the upstream requirements allow newer versions:

```powershell
py -3.10 -m venv .venv-yolov7
.\.venv-yolov7\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r external/yolov7/requirements.txt
pip install --force-reinstall torch==1.13.1+cpu torchvision==0.14.1+cpu --index-url https://download.pytorch.org/whl/cpu
pip install numpy==1.23.5
python -m pip check
```

Keep the main `.venv` active for Streamlit. The app launches official YOLOv7 inference with the legacy environment specified by `CHILLI_YOLOV7_PYTHON`.

## 4. Prepare folder dataset

```powershell
python scripts/prepare_dataset.py --source dataset_raw --output dataset --seed 42
```

If your class folder names differ, rename them to the names above or edit `configs/classes.json` and pass the edited class list. The script checks that all expected classes exist and reports image counts.

## 5. Train YOLOv8 classification (recommended first)

CPU training is slow. Start with 20-30 epochs to verify the pipeline, then increase to 80-100 if the dataset and time permit.

```powershell
python scripts/train_yolov8.py --data dataset --epochs 30 --imgsz 224 --batch 8 --model yolov8n-cls.pt
```

The best checkpoint is normally written under:
`runs/classify/chilli_yolov8/weights/best.pt`.

## 6. Train YOLOv5 classification

```powershell
python scripts/train_yolov5.py --repo external/yolov5 --data dataset --epochs 30 --img 224 --batch 8
```

This invokes the official `classify/train.py` entry point. Checkpoint output is under the YOLOv5 classification runs directory.

## 7. Train YOLOv7 on real bounding boxes

YOLOv7 requires a detection dataset with real object boxes. The expected layout is:

```powershell
annotated_dataset\
  data.yaml
  images\train\...
  images\val\...
  labels\train\...
  labels\val\...
```

Each image must have a matching YOLO-format `.txt` label file with rows in `class_id x_center y_center width height` format and normalized coordinates. Empty label files are valid for images with no target objects. `data.yaml` must define `train`, `val`, `nc`, and `names`.

Example `data.yaml`:

```yaml
path: C:\path\to\annotated_dataset
train: images/train
val: images/val
nc: 6
names:
  - Healthy_Leaf
  - Bacterial_Leaf_Spot
  - Cercospora_Leaf_Spot
  - Powdery_Mildew
  - Chilli_Leaf_Curl_Virus
  - Nutrient_Deficiency
```

Train from scratch using the compatible Python 3.10 environment:

```powershell
.\.venv-yolov7\Scripts\python.exe scripts\train_yolov7.py --repo external\yolov7 --data C:\path\to\annotated_dataset\data.yaml --epochs 30 --img 416 --batch 1 --device cpu
```

The trainer rejects the old generated full-image proxy labels. It writes `best.pt`, `last.pt`, and a copy of the training `data.yaml` beneath `external/yolov7/runs/train/<run-name>/`.

## 8. Validation and comparison

YOLOv8:

```powershell
python scripts/evaluate_yolov8.py --weights runs/classify/chilli_yolov8/weights/best.pt --data dataset --split test
```

YOLOv5:

```powershell
python external/yolov5/classify/val.py --weights runs/train-cls/chilli_yolov5/weights/best.pt --data dataset --img 224 --device cpu
```

YOLOv5 output folder names may differ if you changed `--name`; use the actual path printed by training. Record its Top-1 accuracy in `results/metrics_yolov5.json` using the example format below. YOLOv8 evaluation automatically writes `results/metrics_yolov8.json`.

```json
{"model":"YOLOv5-cls","task":"classification","top1_accuracy":0.85,"notes":"Copy the Top-1 accuracy reported by classify/val.py"}
```

Then:

```powershell
python scripts/compare_models.py
```

The comparison script compares Top-1 accuracy only between classification models. YOLOv7 detection metrics are not comparable with classification accuracy.

## 9. Predict one image (YOLOv8)

```powershell
python scripts/predict.py --weights runs/classify/chilli_yolov8/weights/best.pt --image sample_leaf.jpg
```

## 10. Web application and deployment

The Vercel entry point is `app.py`, a FastAPI application that serves a responsive
web interface and the `/api/predict` inference endpoint. Vercel detects its
module-level `app` object. Run the web app locally with `uvicorn app:app --reload`.
The serverless web interface currently supports YOLOv8 classification; the previous
Streamlit interface remains available as `streamlit_app.py` for local YOLOv5/YOLOv7
workflows:

```powershell
.\.venv\Scripts\streamlit.exe run streamlit_app.py
```

The Vercel runtime installs only the lightweight dependencies in `requirements.txt` and runs classification with ONNX Runtime; PyTorch and Ultralytics remain in `requirements-training.txt` for training and the local Streamlit app. Export a trained YOLOv8 classification checkpoint after training:

```powershell
python scripts/export_yolov8_onnx.py --weights runs/classify/chilli_yolov8/weights/best.pt --output models/yolov8/best.onnx --imgsz 224
```

Commit both `models/yolov8/best.onnx` and its generated `best.classes.json` sidecar so Vercel can package the model assets. The function bundle includes files under `models/yolov8/` and the endpoint accepts JPG, PNG, and WebP uploads up to 8 MB. Override the model path with `CHILLI_YOLOV8_MODEL` and the class metadata path with `CHILLI_YOLOV8_CLASSES`. Without the exported model and metadata, the health and UI routes still deploy, while `/api/predict` returns a clear 503 until those assets are added.

The legacy Streamlit app loads YOLOv5 classification checkpoints with the bundled
`external/yolov5` inference code and YOLOv8 checkpoints with Ultralytics.
It prefers `best.pt` over `last.pt` in `models/<model>/` and the respective
training run folders. Set `CHILLI_YOLOV5_MODEL`, `CHILLI_YOLOV8_MODEL`, or the
legacy `CHILLI_MODEL` variable to override a checkpoint path.

YOLOv7 runs the official `external/yolov7/detect.py` pipeline. It displays the
annotated image, each detected class, confidence, and normalized box. Its
checkpoint must have a companion `data.yaml` next to the training run directory
(saved there by `train_yolov7.py`), or be configured with
`CHILLI_YOLOV7_DATA`. The Streamlit environment should be the main `.venv`;
point inference to the Python 3.10 environment before starting the app:

```powershell
$env:CHILLI_YOLOV7_PYTHON=(Resolve-Path .venv-yolov7\Scripts\python.exe).Path
streamlit run app.py
```

YOLOv7 remains unavailable until a genuine detection checkpoint is trained or
placed in `models/yolov7/best.pt` (or `last.pt`). The app does not infer a
disease from the existing proxy labels.

## 11. CPU performance guidance

- Use `yolov8n-cls.pt` first; it is a small model.
- Start with `imgsz=160` or `224`, batch 4-8, workers 0 on Windows.
- CPU training can take hours or days depending on image count and laptop CPU. Your 4 GB RAM laptop may struggle with all three models. Close other applications and begin with a small test run.
- Do not train all models simultaneously.
- A high validation score on a small or duplicated dataset is not reliable. Keep a held-out test split and report per-class precision/recall/F1, confusion matrix, dataset size, and training settings.

## 12. Research reporting

Report YOLOv5-cls and YOLOv8-cls using Top-1 accuracy, macro precision, macro recall, macro F1, confusion matrix, model size, and CPU inference time. Report YOLOv7 separately as detection (mAP50/mAP50-95) using genuine annotated boxes. Never invent performance values; use measured results from your run.
