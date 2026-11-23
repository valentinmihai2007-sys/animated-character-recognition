from pathlib import Path
import os
import argparse

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_CONFIG = PROJECT_ROOT / "data" / "invincible_908" / "data.yaml"


def main():
    parser = argparse.ArgumentParser(description="Train or fine-tune the character detector.")
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATASET_CONFIG,
        help="Dataset YAML (default: data/invincible_908/data.yaml)",
    )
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

    # Ultralytics resolves relative paths inside data.yaml from the current directory.
    os.chdir(PROJECT_ROOT)
    dataset_config = args.data if args.data.is_absolute() else PROJECT_ROOT / args.data
    dataset_config = dataset_config.resolve()
    if not dataset_config.is_file():
        raise FileNotFoundError(f"Dataset configuration not found: {dataset_config}")

    weights = args.weights if args.weights.is_absolute() else PROJECT_ROOT / args.weights
    weights = weights.resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Starting checkpoint not found: {weights}")

    print("Starting training...", flush=True)

    model = YOLO(str(weights))

    print("Model loaded.", flush=True)
    print(f"Dataset config: {dataset_config}", flush=True)

    results = model.train(
        data=str(dataset_config),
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
