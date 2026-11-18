from pathlib import Path
import os

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_CONFIG = PROJECT_ROOT / "data" / "invincible_908" / "data.yaml"

def main():
    if not DATASET_CONFIG.is_file():
        raise FileNotFoundError(f"Dataset configuration not found: {DATASET_CONFIG}")

    # Ultralytics resolves relative paths inside data.yaml from the current directory.
    os.chdir(PROJECT_ROOT)
    print("Starting training...", flush=True)

    model = YOLO("yolo11n.pt")

    print("Model loaded.", flush=True)
    print(f"Dataset config: {DATASET_CONFIG}", flush=True)
    print(f"Dataset exists: {DATASET_CONFIG.exists()}", flush=True)

    results = model.train(
        data=str(DATASET_CONFIG),
        # A short CPU-friendly pilot. Increase epochs and image size for final runs,
        # preferably on a CUDA-capable GPU and after reviewing the draft labels.
        epochs=10,
        imgsz=416,
        batch=8,
        patience=5,
        workers=0,
        cache=False,
        name="invincible_908_hardnegatives_v1",
        exist_ok=True,
    )

    print("Training finished.", flush=True)
    print(results, flush=True)


if __name__ == "__main__":
    main()
