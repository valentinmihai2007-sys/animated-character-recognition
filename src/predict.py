import argparse
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = PROJECT_ROOT / "runs" / "detect" / "invincible_908_corrected_v1" / "weights" / "best.pt"
DEFAULT_SOURCE = PROJECT_ROOT / "data" / "invincible_908" / "test" / "images"


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect Invincible characters in images or videos.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="Image, folder, or video to process")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="YOLO checkpoint")
    parser.add_argument(
        "--conf",
        type=float,
        default=0.50,
        help="Minimum detection confidence (higher values reduce weak detections)",
    )
    args = parser.parse_args()

    source = args.source if args.source.is_absolute() else PROJECT_ROOT / args.source
    weights = args.weights if args.weights.is_absolute() else PROJECT_ROOT / args.weights
    if not source.exists():
        parser.error(f"Source does not exist: {source}")
    if not weights.is_file():
        parser.error(f"Weights not found: {weights}. Train the model first with python main.py.")

    model = YOLO(str(weights))
    results = model.predict(source=str(source), conf=args.conf, imgsz=416, save=True)
    for result in results:
        detections = len(result.boxes) if result.boxes is not None else 0
        print(f"{result.path}: {detections} character detection(s)")
        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())
                confidence = float(box.conf.item())
                print(f"  {model.names[class_id]} ({confidence:.2f})")


if __name__ == "__main__":
    main()
