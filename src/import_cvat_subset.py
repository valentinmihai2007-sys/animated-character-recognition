"""Import only images listed in a CVAT-for-images XML ZIP and their YOLO labels."""

from __future__ import annotations

import argparse
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "invincible_908"
CLASS_IDS = {"Invincible": 0, "Atom-Eve": 1, "Atom Eve": 1, "Omni-Man": 2}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotation_zip", type=Path, help="CVAT for images 1.1 annotation ZIP")
    parser.add_argument("frames_dir", type=Path, help="Folder containing the matching clean images")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="YOLO dataset root")
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--subdir", default="cvat_subset", help="New images/labels subfolder")
    parser.add_argument(
        "--skip-empty",
        action="store_true",
        help="Exclude CVAT image records with no boxes (safer when unannotated targets were skipped)",
    )
    parser.add_argument("--apply", action="store_true", help="Copy matched images and write labels")
    return parser.parse_args()


def annotation_root(zip_path: Path) -> ET.Element:
    with zipfile.ZipFile(zip_path) as archive:
        xml_files = [n for n in archive.namelist() if n.lower().endswith("annotations.xml")]
        if len(xml_files) != 1:
            raise ValueError(f"Expected one annotations.xml in ZIP, found: {xml_files}")
        return ET.fromstring(archive.read(xml_files[0]))


def convert_annotations(root: ET.Element, frames_dir: Path, skip_empty: bool):
    images = root.findall("image")
    if not images:
        raise ValueError("No image records found in CVAT annotations")

    records = []
    empty_count = 0
    used_names: set[str] = set()
    class_counts: Counter[str] = Counter()
    for image in images:
        raw_name = image.get("name", "").replace("\\", "/")
        name = PurePosixPath(raw_name).name
        if not name or name in used_names or ".." in PurePosixPath(raw_name).parts:
            raise ValueError(f"Invalid or duplicate image name in XML: {raw_name!r}")
        used_names.add(name)
        source = frames_dir / name
        if not source.is_file():
            raise FileNotFoundError(f"CVAT image is missing from frames folder: {source}")

        width, height = int(image.get("width", "0")), int(image.get("height", "0"))
        pixels = cv2.imread(str(source))
        if pixels is None:
            raise ValueError(f"Could not read image: {source}")
        actual_height, actual_width = pixels.shape[:2]
        if (actual_width, actual_height) != (width, height):
            raise ValueError(
                f"Dimensions differ for {name}: XML {width}x{height}, "
                f"image {actual_width}x{actual_height}"
            )

        rows = []
        for shape in image:
            if shape.tag != "box":
                raise ValueError(f"Unsupported CVAT shape {shape.tag!r} in {name}; expected boxes")
            label = shape.get("label", "")
            if label not in CLASS_IDS:
                raise ValueError(f"Unknown class {label!r} in {name}")
            x1, y1, x2, y2 = (float(shape.get(key, "nan")) for key in ("xtl", "ytl", "xbr", "ybr"))
            x1, x2 = max(0.0, min(x1, width)), max(0.0, min(x2, width))
            y1, y2 = max(0.0, min(y1, height)), max(0.0, min(y2, height))
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"Invalid box for {label} in {name}: {(x1, y1, x2, y2)}")
            xc, yc = (x1 + x2) / (2 * width), (y1 + y2) / (2 * height)
            bw, bh = (x2 - x1) / width, (y2 - y1) / height
            rows.append(f"{CLASS_IDS[label]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            class_counts[label] += 1
        if not rows:
            empty_count += 1
            if skip_empty:
                continue
        records.append((name, source, rows))
    return records, class_counts, empty_count


def install(records, dataset_root: Path, split: str, subdir: str) -> None:
    images_target = dataset_root / split / "images" / subdir
    labels_target = dataset_root / split / "labels" / subdir
    stage_root = dataset_root / split / f".cvat_import_{subdir}_staging"
    if images_target.exists() or labels_target.exists() or stage_root.exists():
        raise FileExistsError(
            f"Target or staging folder already exists for {subdir!r}; choose a new --subdir"
        )

    stage_images = stage_root / "images"
    stage_labels = stage_root / "labels"
    stage_images.mkdir(parents=True)
    stage_labels.mkdir(parents=True)
    for name, source, rows in records:
        shutil.copy2(source, stage_images / name)
        (stage_labels / f"{Path(name).stem}.txt").write_text(
            "\n".join(rows) + ("\n" if rows else ""), encoding="utf-8"
        )

    images_target.parent.mkdir(parents=True, exist_ok=True)
    labels_target.parent.mkdir(parents=True, exist_ok=True)
    stage_images.rename(images_target)
    try:
        stage_labels.rename(labels_target)
    except Exception:
        images_target.rename(stage_images)
        raise
    stage_root.rmdir()


def main() -> int:
    args = parse_args()
    zip_path = args.annotation_zip.expanduser().resolve()
    frames_dir = args.frames_dir.expanduser().resolve()
    dataset_root = args.dataset.expanduser()
    if not dataset_root.is_absolute():
        dataset_root = PROJECT_ROOT / dataset_root
    dataset_root = dataset_root.resolve()
    if not zip_path.is_file():
        raise FileNotFoundError(zip_path)
    if not frames_dir.is_dir():
        raise NotADirectoryError(frames_dir)
    if not dataset_root.is_dir():
        raise NotADirectoryError(dataset_root)
    if not args.subdir or Path(args.subdir).name != args.subdir or args.subdir.startswith("."):
        raise ValueError("--subdir must be a simple folder name")

    root = annotation_root(zip_path)
    xml_image_count = len(root.findall("image"))
    records, class_counts, empty_count = convert_annotations(root, frames_dir, args.skip_empty)
    all_frame_count = sum(1 for p in frames_dir.iterdir() if p.is_file())
    print(f"Validated {xml_image_count} CVAT image records against {all_frame_count} source frames")
    print(f"CVAT records with no boxes: {empty_count}; skipped by option: {empty_count if args.skip_empty else 0}")
    print(f"Source frames absent from XML: {all_frame_count - xml_image_count}")
    print(f"Frames selected for import: {len(records)}")
    print(f"Boxes by class: {dict(class_counts)}")
    print(f"Empty annotation files to create: {sum(not rows for _, _, rows in records)}")
    if not args.apply:
        print("Preview only; no dataset files changed. Re-run with --apply to install this subset.")
        return 0

    install(records, dataset_root, args.split, args.subdir)
    print(f"Imported {len(records)} images/labels under {args.split} as {args.subdir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
