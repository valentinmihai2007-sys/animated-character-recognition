"""Sample a video into clean CVAT-ready frames and a prediction review queue."""

import argparse
import csv
from datetime import timedelta
from pathlib import Path

import cv2
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = (
    PROJECT_ROOT
    / "runs"
    / "detect"
    / "invincible_908_corrected_v1"
    / "weights"
    / "best.pt"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sample a video into clean frames for CVAT and save model detections "
            "in a review CSV and preview images."
        )
    )
    parser.add_argument("--source", required=True, type=Path, help="Input video")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="YOLO checkpoint")
    parser.add_argument(
        "--output",
        type=Path,
        help="Output folder (default: runs/review/<video-name>_review)",
    )
    parser.add_argument(
        "--every-seconds",
        type=float,
        default=0.5,
        help="Sample interval in seconds (default: 0.5)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.15,
        help="Low detection cutoff for collecting possible false positives",
    )
    parser.add_argument("--imgsz", type=int, default=416, help="Inference image size")
    return parser.parse_args()


def unique_output_dir(path: Path) -> Path:
    candidate = path
    suffix = 2
    while candidate.exists():
        candidate = path.with_name(f"{path.name}_{suffix}")
        suffix += 1
    return candidate


def main() -> None:
    args = parse_args()
    source = args.source.expanduser().resolve()
    weights = args.weights.expanduser()
    if not weights.is_absolute():
        weights = PROJECT_ROOT / weights
    weights = weights.resolve()

    if not source.is_file():
        raise SystemExit(f"Video not found: {source}")
    if not weights.is_file():
        raise SystemExit(f"Checkpoint not found: {weights}")
    if args.every_seconds <= 0:
        raise SystemExit("--every-seconds must be greater than zero")
    if not 0 <= args.conf <= 1:
        raise SystemExit("--conf must be between 0 and 1")

    output = args.output.expanduser() if args.output else (
        PROJECT_ROOT / "runs" / "review" / f"{source.stem}_review"
    )
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    output = unique_output_dir(output.resolve())
    clean_dir = output / "frames"
    preview_dir = output / "predictions"
    clean_dir.mkdir(parents=True)
    preview_dir.mkdir(parents=True)

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise SystemExit(f"Could not open video: {source}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        capture.release()
        raise SystemExit("Could not read a valid frame rate from the video")
    frame_stride = max(1, round(fps * args.every_seconds))

    model = YOLO(str(weights))
    csv_path = output / "review_queue.csv"
    sampled = 0
    frame_index = 0
    try:
        with csv_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
            columns = [
                "frame_index",
                "timestamp_seconds",
                "timestamp",
                "clean_image",
                "prediction_preview",
                "detection_count",
                "predicted_class",
                "confidence",
                "x1",
                "y1",
                "x2",
                "y2",
            ]
            writer = csv.DictWriter(csv_file, fieldnames=columns)
            writer.writeheader()

            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame_index % frame_stride == 0:
                    timestamp_seconds = frame_index / fps
                    stamp = str(timedelta(seconds=timestamp_seconds)).split(".")[0].replace(":", "-")
                    image_name = f"frame_{frame_index:06d}_t{stamp}.jpg"
                    clean_path = clean_dir / image_name
                    preview_path = preview_dir / image_name
                    if not cv2.imwrite(str(clean_path), frame):
                        raise OSError(f"Could not save frame: {clean_path}")

                    result = model.predict(
                        source=frame,
                        conf=args.conf,
                        imgsz=args.imgsz,
                        verbose=False,
                    )[0]
                    boxes = result.boxes
                    detection_count = len(boxes) if boxes is not None else 0
                    preview = result.plot() if detection_count else frame.copy()
                    if detection_count == 0:
                        cv2.putText(
                            preview,
                            "No detections above review cutoff",
                            (12, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 220, 255),
                            2,
                            cv2.LINE_AA,
                        )
                    if not cv2.imwrite(str(preview_path), preview):
                        raise OSError(f"Could not save preview: {preview_path}")

                    common = {
                        "frame_index": frame_index,
                        "timestamp_seconds": f"{timestamp_seconds:.3f}",
                        "timestamp": str(timedelta(seconds=timestamp_seconds)),
                        "clean_image": str(clean_path.relative_to(output)),
                        "prediction_preview": str(preview_path.relative_to(output)),
                        "detection_count": detection_count,
                    }
                    if detection_count == 0:
                        writer.writerow(common)
                    else:
                        for box in boxes:
                            coords = box.xyxy[0].tolist()
                            writer.writerow(
                                {
                                    **common,
                                    "predicted_class": model.names[int(box.cls.item())],
                                    "confidence": f"{float(box.conf.item()):.4f}",
                                    "x1": f"{coords[0]:.1f}",
                                    "y1": f"{coords[1]:.1f}",
                                    "x2": f"{coords[2]:.1f}",
                                    "y2": f"{coords[3]:.1f}",
                                }
                            )
                    sampled += 1
                frame_index += 1
    finally:
        capture.release()

    print(f"Sampled {sampled} frames from {source}")
    print(f"CVAT-ready clean frames: {clean_dir}")
    print(f"Prediction previews: {preview_dir}")
    print(f"Review CSV: {csv_path}")
    print("Review the clean frames in CVAT; use the previews and CSV to find likely errors.")


if __name__ == "__main__":
    main()
