"""Report image/label pairing and class counts for each dataset split."""

import argparse
from collections import Counter
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
CLASS_NAMES = {0: "Invincible", 1: "Atom Eve", 2: "Omni-Man"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/invincible_908"))
    args = parser.parse_args()

    for split in ("train", "val", "test"):
        image_root = args.dataset / split / "images"
        label_root = args.dataset / split / "labels"
        if not image_root.is_dir() or not label_root.is_dir():
            print(f"{split}: missing images or labels directory under {args.dataset}")
            continue

        images = {p.relative_to(image_root).with_suffix("") for p in image_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES}
        labels = {p.relative_to(label_root).with_suffix("") for p in label_root.rglob("*.txt")}
        counts = Counter()
        malformed = []
        for label_file in label_root.rglob("*.txt"):
            for line_no, line in enumerate(label_file.read_text(encoding="utf-8").splitlines(), 1):
                parts = line.split()
                if not parts:
                    continue
                try:
                    class_id = int(parts[0])
                    values = [float(v) for v in parts[1:]]
                    if class_id not in CLASS_NAMES or len(values) != 4 or any(not 0 <= v <= 1 for v in values) or values[2] <= 0 or values[3] <= 0:
                        raise ValueError
                except ValueError:
                    malformed.append(f"{label_file}:{line_no}")
                    continue
                counts[class_id] += 1

        print(f"\n--- {split.upper()} ---")
        print(f"Images: {len(images)} | labels: {len(labels)} | empty label files: {sum(1 for p in label_root.rglob('*.txt') if not p.read_text(encoding='utf-8').strip())}")
        print(f"Images without label files: {len(images - labels)} | labels without images: {len(labels - images)}")
        for class_id, name in CLASS_NAMES.items():
            print(f"{name}: {counts[class_id]} instances")
        print(f"Malformed/invalid rows: {len(malformed)}")
        for item in malformed[:10]:
            print(f"  {item}")


if __name__ == "__main__":
    main()
