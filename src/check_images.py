"""Check that OpenCV can read images in a dataset split."""
import argparse
from pathlib import Path
import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/invincible_908"))
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    args = parser.parse_args()
    root = args.dataset / args.split / "images"
    images = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"})
    if not root.is_dir():
        parser.error(f"Image directory not found: {root}")
    failed = [p for p in images if cv2.imread(str(p)) is None]
    print(f"Images: {len(images)} | readable: {len(images)-len(failed)} | unreadable: {len(failed)}")
    for path in failed:
        print(f"  {path}")

if __name__ == "__main__":
    main()
