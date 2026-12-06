import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a trained YOLOv8 classification checkpoint for lightweight ONNX inference."
    )
    parser.add_argument("--weights", required=True, help="Path to the trained YOLOv8 classification .pt checkpoint.")
    parser.add_argument("--output", default="models/yolov8/best.onnx", help="Destination ONNX model path.")
    parser.add_argument("--imgsz", type=int, default=224, help="Square input size used during training.")
    args = parser.parse_args()

    weights = Path(args.weights).expanduser().resolve()
    if not weights.is_file():
        raise SystemExit(f"Checkpoint not found: {weights}")

    model = YOLO(str(weights))
    exported_path = Path(
        model.export(format="onnx", imgsz=args.imgsz, dynamic=False, simplify=False)
    ).resolve()
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if exported_path != output_path:
        shutil.copy2(exported_path, output_path)

    model_names = model.names
    class_names = [model_names[index] for index in range(len(model_names))]
    names_path = output_path.with_suffix(".classes.json")
    names_path.write_text(json.dumps(class_names, indent=2) + "\n", encoding="utf-8")

    print(f"ONNX model: {output_path}")
    print(f"Class metadata: {names_path}")
    print("Commit both files so the Vercel function can load them.")


if __name__ == "__main__":
    main()
