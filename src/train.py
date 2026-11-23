from pathlib import Path
import os
import argparse

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_CONFIG = PROJECT_ROOT / "data" / "invincible_908" / "data.yaml"


def main():
    parser = argparse.ArgumentParser(description="Train or fine-tune the character detector.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=PROJECT_ROOT / "yolo11n.pt",
        help="Starting checkpoint (default: project-root yolo11n.pt)",
    )
    parser.add_argument(
        "--name",
        default="invincible_908_experiment",
        help="Unique name for this training run under runs/detect",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()

    if not DATASET_CONFIG.is_file():
        raise FileNotFoundError(f"Dataset configuration not found: {DATASET_CONFIG}")

    # Ultralytics resolves relative paths inside data.yaml from the current directory.
    os.chdir(PROJECT_ROOT)
    weights = args.weights if args.weights.is_absolute() else PROJECT_ROOT / args.weights
    weights = weights.resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Starting checkpoint not found: {weights}")

    print("Starting training...", flush=True)

    model = YOLO(str(weights))

    print("Model loaded.", flush=True)
    print(f"Dataset config: {DATASET_CONFIG}", flush=True)
    print(f"Dataset exists: {DATASET_CONFIG.exists()}", flush=True)

    results = model.train(
        data=str(DATASET_CONFIG),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=5,
        workers=0,
        cache=False,
        name=args.name,
        exist_ok=False,
    )

    print("Training finished.", flush=True)
    print(results, flush=True)


if __name__ == "__main__":
    main()
