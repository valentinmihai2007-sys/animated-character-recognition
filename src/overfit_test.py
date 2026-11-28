from pathlib import Path
import shutil

from ultralytics import YOLO


ROOT = Path("data/invincible_908")
OVERFIT = ROOT / "overfit"

IMAGES = ["003.png", "012.png", "016.png"]


def main():
    # Curățăm testul anterior, dacă există
    if OVERFIT.exists():
        shutil.rmtree(OVERFIT)

    # Creăm structura
    (OVERFIT / "images").mkdir(parents=True)
    (OVERFIT / "labels").mkdir(parents=True)

    # Copiem cele 3 imagini + label-urile
    for name in IMAGES:
        image = ROOT / "train" / "images" / name
        label = ROOT / "train" / "labels" / name.replace(".png", ".txt")

        shutil.copy2(image, OVERFIT / "images" / name)
        shutil.copy2(label, OVERFIT / "labels" / label.name)

    # Config separat
    yaml_path = OVERFIT / "data.yaml"

    yaml_path.write_text(
        """path: data/invincible_908/overfit

train: images
val: images

names:
  0: Invincible
  1: Atom Eve
  2: Omni-Man
""",
        encoding="utf-8",
    )

    print("Created overfit dataset:")
    print("Images:", IMAGES)
    print("Config:", yaml_path)

    model = YOLO("yolo11n.pt")

    model.train(
        data=str(yaml_path),
        epochs=100,
        imgsz=640,
        batch=3,
        workers=0,
        patience=100,
        augment=False,
        project="runs/detect",
        name="overfit_test",
        exist_ok=True,
    )

    print("Overfit training finished.")


if __name__ == "__main__":
    main()


