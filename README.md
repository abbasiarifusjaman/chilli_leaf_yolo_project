# Chilli Leaf Disease Detection (10 Classes)

A CPU-first research project for folder-based image classification with YOLOv5-cls and YOLOv8-cls, plus an optional YOLOv7 full-image detection experiment.

## Important methodology note
Your source dataset is arranged as `class_name/image.jpg`. This is an **image-classification** dataset, not a bounding-box detection dataset. YOLOv5 has a classification trainer and YOLOv8 supports classification directly. The official YOLOv7 repository is primarily an object-detection implementation. To include a YOLOv7 experiment without inventing manual boxes, this project creates one near-full-image box per image and trains YOLOv7 to detect the image's class. This is a **full-image proxy detection experiment**, not a true leaf/lesion detector. Its mAP is not directly comparable with the classification Top-1 accuracy of YOLOv5/YOLOv8.

If you need actual leaf/lesion localization, annotate bounding boxes using CVAT or Label Studio and train YOLOv7 as a normal detector.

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

## 3. Windows CPU setup (PowerShell)

Python 3.10 or 3.11 is recommended for compatibility with older YOLO repositories.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install CPU PyTorch first:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Then install project dependencies:

```powershell
pip install -r requirements.txt
```

For YOLOv5, clone its official repository:

```powershell
git clone https://github.com/ultralytics/yolov5.git external/yolov5
pip install -r external/yolov5/requirements.txt
```

For YOLOv7 proxy detection (optional):

```powershell
git clone https://github.com/WongKinYiu/yolov7.git external/yolov7
pip install -r external/yolov7/requirements.txt
```

Some older YOLOv7 dependencies may not install cleanly on newer Python/PyTorch versions. Use a separate Python 3.10 environment if required. Do not blindly downgrade a working environment; record package versions for reproducibility.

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

## 7. Optional YOLOv7 experiment from class folders

This converts every image to one detection target covering almost the entire image, with the class ID equal to its folder. Then it invokes official YOLOv7 detection training.

```powershell
python scripts/prepare_yolov7_proxy.py --source dataset --output dataset_yolov7
python scripts/train_yolov7_proxy.py --repo external/yolov7 --data dataset_yolov7/data.yaml --epochs 30 --img 416 --batch 4
```

This proxy is useful only as an experimental class-from-whole-image detection baseline. It does not teach YOLOv7 where lesions are. Do not report its detection mAP as directly equivalent to classification accuracy.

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

The comparison script deliberately compares Top-1 accuracy only between classification models. YOLOv7 proxy detection metrics are listed separately.

## 9. Predict one image (YOLOv8)

```powershell
python scripts/predict.py --weights runs/classify/chilli_yolov8/weights/best.pt --image sample_leaf.jpg
```

## 10. Streamlit application

```powershell
streamlit run app.py
```

The app loads YOLOv5 classification checkpoints with the bundled
`external/yolov5` inference code and YOLOv8 checkpoints with Ultralytics.
It checks the configured `models/<model>/best.pt` paths, then searches the
respective training run folders. YOLOv7 uses its separate
detection runner and the full-image proxy dataset described above; the app
searches for its checkpoint under
`external/yolov7/runs/train/chilli_yolov7_proxy/weights/best.pt`. YOLOv7 is not
available in the app until that training step has produced a checkpoint.

Alternatively, set `CHILLI_MODEL` to a specific YOLOv8 checkpoint:

```powershell
$env:CHILLI_MODEL="runs/classify/chilli_yolov8/weights/best.pt"
streamlit run app.py
```

## 11. CPU performance guidance

- Use `yolov8n-cls.pt` first; it is a small model.
- Start with `imgsz=160` or `224`, batch 4-8, workers 0 on Windows.
- CPU training can take hours or days depending on image count and laptop CPU. Your 4 GB RAM laptop may struggle with all three models. Close other applications and begin with a small test run.
- Do not train all models simultaneously.
- A high validation score on a small or duplicated dataset is not reliable. Keep a held-out test split and report per-class precision/recall/F1, confusion matrix, dataset size, and training settings.

## 12. Research reporting

Report YOLOv5-cls and YOLOv8-cls using Top-1 accuracy, macro precision, macro recall, macro F1, confusion matrix, model size, and CPU inference time. Report YOLOv7 proxy separately as detection (mAP50/mAP50-95) and explain the full-image-box limitation. Never invent performance values; use measured results from your run.
