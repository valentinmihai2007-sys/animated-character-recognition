"""Check image/label pairing in the selected dataset split."""
import argparse
from pathlib import Path

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/invincible_908"))
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    args = parser.parse_args()
    base = args.dataset / args.split
    images_dir, labels_dir = base / "images", base / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        parser.error(f"Expected images and labels folders under {base}")
    images = {p.relative_to(images_dir).with_suffix("") for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS}
    labels = {p.relative_to(labels_dir).with_suffix("") for p in labels_dir.rglob("*.txt")}
    print(f"Images: {len(images)} | labels: {len(labels)}")
    print(f"Images without labels: {len(images-labels)}")
    for name in sorted(images-labels): print(f"  {name}")
    print(f"Labels without images: {len(labels-images)}")
    for name in sorted(labels-images): print(f"  {name}")

if __name__ == "__main__":
    main()
