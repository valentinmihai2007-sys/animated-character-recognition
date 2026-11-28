"""Run the preferred character detector on an image, folder, or video."""

import argparse
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = PROJECT_ROOT / "runs" / "detect" / "invincible_908_corrected_v1" / "weights" / "best.pt"
DEFAULT_SOURCE = PROJECT_ROOT / "data" / "invincible_908" / "test" / "images"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="Image, folder, or video")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="YOLO checkpoint")
    parser.add_argument("--conf", type=float, default=0.50, help="Minimum confidence")
    args = parser.parse_args()

    source = args.source if args.source.is_absolute() else PROJECT_ROOT / args.source
    weights = args.weights if args.weights.is_absolute() else PROJECT_ROOT / args.weights
    if not source.exists():
        parser.error(f"Source does not exist: {source}")
    if not weights.is_file():
        parser.error(f"Checkpoint not found: {weights}")

    model = YOLO(str(weights))
    for result in model.predict(source=str(source), conf=args.conf, imgsz=416, save=True):
        boxes = result.boxes
        print(f"{result.path}: {len(boxes) if boxes is not None else 0} detection(s)")
        if boxes is not None:
            for box in boxes:
                print(f"  {model.names[int(box.cls.item())]} ({float(box.conf.item()):.2f})")


if __name__ == "__main__":
    main()
