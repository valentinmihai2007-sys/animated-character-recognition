"""Validate normalized YOLO detection labels in a dataset split."""

import argparse
from pathlib import Path

CLASS_NAMES = {0: "Invincible", 1: "Atom Eve", 2: "Omni-Man"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/invincible_908"))
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    args = parser.parse_args()
    labels_dir = args.dataset / args.split / "labels"
    if not labels_dir.is_dir():
        parser.error(f"Labels directory not found: {labels_dir}")

    counts = {class_id: 0 for class_id in CLASS_NAMES}
    issues = 0
    files = list(labels_dir.rglob("*.txt"))
    for path in files:
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            parts = line.split()
            if not parts:
                continue
            try:
                class_id = int(parts[0])
                box = [float(value) for value in parts[1:]]
                if class_id not in CLASS_NAMES or len(box) != 4 or any(not 0 <= v <= 1 for v in box) or box[2] <= 0 or box[3] <= 0:
                    raise ValueError
            except ValueError:
                issues += 1
                print(f"Invalid label row: {path}:{line_no}")
                continue
            counts[class_id] += 1

    print(f"Split: {args.split} | label files: {len(files)} | invalid rows: {issues}")
    for class_id, name in CLASS_NAMES.items():
        print(f"{name}: {counts[class_id]} instances")


if __name__ == "__main__":
    main()
