"""List classes present in YOLO label files for a split."""
import argparse
from pathlib import Path

CLASS_NAMES = {0: "Invincible", 1: "Atom Eve", 2: "Omni-Man"}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/invincible_908"))
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    args = parser.parse_args()
    labels_dir = args.dataset / args.split / "labels"
    if not labels_dir.is_dir(): parser.error(f"Labels directory not found: {labels_dir}")
    for path in sorted(labels_dir.rglob("*.txt")):
        classes = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                class_id = int(line.split()[0])
                classes.append(CLASS_NAMES.get(class_id, f"Unknown class {class_id}"))
        print(f"{path.relative_to(labels_dir)}: {', '.join(classes) or '(background / no boxes)'}")

if __name__ == "__main__":
    main()
