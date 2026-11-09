"""Convert a CVAT for images XML ZIP into this project's YOLO detection labels.

Run from the project root. The default is a validation-only preview. Pass
--apply to replace the existing split labels after making a dated backup.
CVAT masks are represented by their enclosing bounding boxes because this
project trains an object-detection model, not a segmentation model.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path, PurePosixPath


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "data" / "invincible_908"
SPLITS = ("train", "val", "test")
CLASS_IDS = {"Invincible": 0, "Atom-Eve": 1, "Omni-Man": 2}
CVAT_IMAGE_PREFIX = "poze_proiect_Yolo/"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_file", type=Path, help="CVAT annotation-only ZIP")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="write converted labels and back up the current labels first",
    )
    return parser.parse_args()


def image_key(cvat_name: str) -> str:
    name = cvat_name.replace("\\", "/")
    if name.startswith(CVAT_IMAGE_PREFIX):
        name = name[len(CVAT_IMAGE_PREFIX) :]
    return PurePosixPath(name).as_posix()


def image_lookup() -> dict[str, tuple[str, Path]]:
    lookup: dict[str, tuple[str, Path]] = {}
    for split in SPLITS:
        image_root = DATASET_ROOT / split / "images"
        if not image_root.is_dir():
            raise FileNotFoundError(f"Missing image directory: {image_root}")
        for image_path in image_root.rglob("*"):
            if image_path.is_file():
                key = image_path.relative_to(image_root).as_posix()
                if key in lookup:
                    raise ValueError(f"Image path appears in more than one split: {key}")
                lookup[key] = (split, image_path)
    return lookup


def convert(zip_file: Path) -> tuple[dict[str, dict[str, list[str]]], Counter[str], int]:
    lookup = image_lookup()
    by_split: dict[str, dict[str, list[str]]] = {s: {} for s in SPLITS}
    class_counts: Counter[str] = Counter()
    seen: set[str] = set()
    matched = 0

    with zipfile.ZipFile(zip_file) as archive:
        xml_candidates = [n for n in archive.namelist() if n.lower().endswith("annotations.xml")]
        if len(xml_candidates) != 1:
            raise ValueError(f"Expected one annotations.xml in ZIP; found {xml_candidates}")
        root = ET.fromstring(archive.read(xml_candidates[0]))

    # CVAT's native image export nests task metadata under <meta><job> and
    # stores label names as child text, rather than a name attribute.
    xml_labels = {
        (label.findtext("name") or "").strip()
        for label in root.findall("./meta/job/labels/label")
    }
    missing_classes = set(CLASS_IDS) - xml_labels
    if missing_classes:
        raise ValueError(f"CVAT XML is missing expected classes: {sorted(missing_classes)}")

    xml_images = root.findall("image")
    for image in xml_images:
        key = image_key(image.attrib["name"])
        if key in seen:
            raise ValueError(f"Duplicate image in CVAT XML: {key}")
        seen.add(key)
        if key not in lookup:
            raise ValueError(f"CVAT image not found in local dataset splits: {key}")

        split, local_image = lookup[key]
        width = int(image.attrib["width"])
        height = int(image.attrib["height"])
        # Check that path matching did not accidentally pair different images.
        try:
            from PIL import Image

            with Image.open(local_image) as picture:
                if picture.size != (width, height):
                    raise ValueError(
                        f"Image dimensions differ for {key}: CVAT {width}x{height}, "
                        f"local {picture.width}x{picture.height}"
                    )
        except ImportError:
            pass

        rows: list[str] = []
        for shape in image:
            if shape.tag not in ("box", "mask"):
                raise ValueError(f"Unsupported CVAT shape {shape.tag!r} in {key}")
            label = shape.attrib["label"]
            if label not in CLASS_IDS:
                raise ValueError(f"Unknown class {label!r} in {key}")
            if shape.tag == "box":
                x1, y1 = float(shape.attrib["xtl"]), float(shape.attrib["ytl"])
                x2, y2 = float(shape.attrib["xbr"]), float(shape.attrib["ybr"])
            else:
                # CVAT's mask left/top/width/height describe the mask's pixel extent.
                x1, y1 = float(shape.attrib["left"]), float(shape.attrib["top"])
                x2 = x1 + float(shape.attrib["width"])
                y2 = y1 + float(shape.attrib["height"])

            x1, x2 = max(0.0, min(x1, width)), max(0.0, min(x2, width))
            y1, y2 = max(0.0, min(y1, height)), max(0.0, min(y2, height))
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"Empty/invalid {shape.tag} bounds in {key}: {(x1, y1, x2, y2)}")
            xc, yc = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
            bw, bh = (x2 - x1) / width, (y2 - y1) / height
            rows.append(f"{CLASS_IDS[label]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            class_counts[label] += 1

        relative_label = PurePosixPath(key).with_suffix(".txt")
        by_split[split][relative_label.as_posix()] = rows
        matched += 1

    missing = sorted(set(lookup) - seen)
    if missing:
        preview = ", ".join(missing[:10])
        raise ValueError(f"CVAT ZIP is missing {len(missing)} local images (first: {preview})")
    return by_split, class_counts, matched


def write_labels(by_split: dict[str, dict[str, list[str]]], apply: bool) -> None:
    if not apply:
        return
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_root = DATASET_ROOT / f"labels_backup_{stamp}"
    stage_root = DATASET_ROOT / f"labels_corrected_staging_{stamp}"
    try:
        for split in SPLITS:
            target = stage_root / split / "labels"
            for relative_name, rows in by_split[split].items():
                output = target / Path(relative_name)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")

        # Stage is complete before the existing labels are moved out of the way.
        for split in SPLITS:
            current = DATASET_ROOT / split / "labels"
            backup = backup_root / split / "labels"
            if current.exists():
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(current), str(backup))
        for split in SPLITS:
            staged = stage_root / split / "labels"
            target = DATASET_ROOT / split / "labels"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(staged), str(target))
    except Exception:
        # Roll back both installed staged folders and folders still in backup.
        for split in SPLITS:
            current = DATASET_ROOT / split / "labels"
            backup = backup_root / split / "labels"
            if backup.exists():
                if current.exists():
                    shutil.rmtree(current)
                shutil.move(str(backup), str(current))
        raise
    finally:
        if stage_root.exists():
            shutil.rmtree(stage_root, ignore_errors=True)
    print(f"Previous labels backed up at: {backup_root}")


def main() -> int:
    args = parse_args()
    zip_file = args.zip_file.expanduser().resolve()
    if not zip_file.is_file():
        raise FileNotFoundError(zip_file)
    by_split, class_counts, matched = convert(zip_file)
    print(f"Validated {matched} annotated images against local train/val/test images.")
    for split in SPLITS:
        print(f"  {split}: {len(by_split[split])} images, {sum(map(len, by_split[split].values()))} objects")
    for name in CLASS_IDS:
        print(f"  {name}: {class_counts[name]} objects")
    if not args.apply:
        print("Preview only; no files changed. Re-run with --apply to install corrected labels.")
        return 0
    write_labels(by_split, apply=True)
    print("Corrected YOLO detection labels installed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
