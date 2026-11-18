"""Import a CVAT video XML ZIP and its source video as YOLO training frames.

The default target is a new subfolder under the existing train split. Images
are sampled every N frames (5 by default); frames with no target receive an
empty label file. Existing files are never overwritten. Use --apply to write.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "data" / "invincible_908"
CLASS_IDS = {"Invincible": 0, "Atom-Eve": 1, "Omni-Man": 2}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotation_zip", type=Path, help="CVAT for video 1.1 ZIP")
    parser.add_argument("video", type=Path, help="Original source video")
    parser.add_argument("--stride", type=int, default=5, help="Keep every Nth video frame")
    parser.add_argument("--apply", action="store_true", help="Write frames/labels into the train split")
    return parser.parse_args()


def read_cvat(zip_path: Path):
    with zipfile.ZipFile(zip_path) as archive:
        xml_files = [name for name in archive.namelist() if name.lower().endswith("annotations.xml")]
        if len(xml_files) != 1:
            raise ValueError(f"Expected one annotations.xml in ZIP; found {xml_files}")
        root = ET.fromstring(archive.read(xml_files[0]))

    task = root.find("./meta/task")
    if task is None:
        raise ValueError("ZIP does not contain CVAT video task metadata")
    if (task.findtext("mode") or "").strip() != "interpolation":
        raise ValueError("Expected a CVAT video task in interpolation mode")

    label_names = [(node.findtext("name") or "").strip() for node in task.findall("./labels/label")]
    if not label_names:
        raise ValueError("No labels found in CVAT task metadata")
    unknown = set(label_names) - set(CLASS_IDS)
    if unknown:
        raise ValueError(f"CVAT labels are not in this project's class map: {sorted(unknown)}")

    declared_size = int(task.findtext("size", "0"))
    start = int(task.findtext("start_frame", "0"))
    stop = int(task.findtext("stop_frame", str(declared_size - 1)))
    source_name = (task.findtext("source") or "").strip()
    original_size = task.find("./original_size")
    dimensions = None
    if original_size is not None:
        dimensions = (int(original_size.findtext("width", "0")), int(original_size.findtext("height", "0")))

    tracks = []
    for track in root.findall("track"):
        label = track.get("label", "")
        if label not in CLASS_IDS:
            raise ValueError(f"Unknown track label: {label!r}")
        boxes = []
        for box in track.findall("box"):
            boxes.append({
                "frame": int(box.get("frame", "-1")),
                "coords": tuple(float(box.get(k, "nan")) for k in ("xtl", "ytl", "xbr", "ybr")),
                "outside": box.get("outside", "0") == "1",
            })
        if boxes:
            boxes.sort(key=lambda item: item["frame"])
            tracks.append((label, boxes))
    return task, label_names, declared_size, start, stop, source_name, dimensions, tracks


def interpolated_boxes(frame: int, tracks, width: int, height: int) -> list[str]:
    rows = []
    for label, boxes in tracks:
        previous = None
        following = None
        for box in boxes:
            if box["frame"] <= frame:
                previous = box
            elif following is None:
                following = box
                break
        if previous is None or previous["outside"]:
            continue

        coords = previous["coords"]
        if following is not None and following["frame"] > previous["frame"]:
            fraction = (frame - previous["frame"]) / (following["frame"] - previous["frame"])
            coords = tuple(a + fraction * (b - a) for a, b in zip(coords, following["coords"]))
        x1, y1, x2, y2 = coords
        x1, x2 = max(0.0, min(x1, width)), max(0.0, min(x2, width))
        y1, y2 = max(0.0, min(y1, height)), max(0.0, min(y2, height))
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Invalid box at frame {frame}: {(x1, y1, x2, y2)}")
        xc, yc = (x1 + x2) / (2 * width), (y1 + y2) / (2 * height)
        bw, bh = (x2 - x1) / width, (y2 - y1) / height
        rows.append(f"{CLASS_IDS[label]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return rows


def main() -> int:
    args = parse_args()
    if args.stride < 1:
        raise ValueError("--stride must be at least 1")
    zip_path, video_path = args.annotation_zip.resolve(), args.video.resolve()
    if not zip_path.is_file() or not video_path.is_file():
        raise FileNotFoundError(f"Missing input file: {zip_path if not zip_path.is_file() else video_path}")

    task, labels, declared_count, start, stop, source_name, declared_dims, tracks = read_cvat(zip_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if frame_count != declared_count or start != 0 or stop != frame_count - 1:
        cap.release()
        raise ValueError(
            f"Frame mismatch: CVAT declares {declared_count} frames ({start}-{stop}), "
            f"video has {frame_count} frames"
        )
    if declared_dims and declared_dims != (width, height):
        cap.release()
        raise ValueError(f"Dimension mismatch: CVAT {declared_dims}, video {(width, height)}")
    if source_name and Path(source_name).name.lower() != video_path.name.lower():
        cap.release()
        raise ValueError(f"Video filename differs from CVAT source: {source_name!r} vs {video_path.name!r}")

    sampled = set(range(0, frame_count, args.stride))
    sampled.add(frame_count - 1)
    frame_rows = {}
    for frame_index in sorted(sampled):
        frame_rows[frame_index] = interpolated_boxes(frame_index, tracks, width, height)

    task_id = task.findtext("id", "unknown")
    folder_name = f"cvat_video_{task_id}"
    image_dir = DATASET_ROOT / "train" / "images" / folder_name
    label_dir = DATASET_ROOT / "train" / "labels" / folder_name
    planned = [image_dir / f"frame_{i:06d}.jpg" for i in sampled]
    planned += [label_dir / f"frame_{i:06d}.txt" for i in sampled]
    manifest_path = DATASET_ROOT / "train" / f"{folder_name}_manifest.json"
    if any(p.exists() for p in planned) or manifest_path.exists():
        cap.release()
        raise FileExistsError(f"Output already exists; refusing to overwrite: {folder_name}")

    counts = Counter(len(rows) for rows in frame_rows.values())
    positive_frames = sum(1 for rows in frame_rows.values() if rows)
    objects = sum(len(rows) for rows in frame_rows.values())
    print(f"CVAT task {task_id}: {frame_count} frames at {fps:g} fps, {width}x{height}")
    print(f"Labels: {', '.join(labels)}; tracks: {len(tracks)}")
    print(f"Sampling every {args.stride} frames (+ last frame): {len(sampled)} images")
    print(f"Positive frames: {positive_frames}; background frames: {len(sampled)-positive_frames}; objects: {objects}")
    if not args.apply:
        cap.release()
        print("Preview only; no files changed. Re-run with --apply to write the training-only supplement.")
        return 0

    image_dir.mkdir(parents=True, exist_ok=False)
    label_dir.mkdir(parents=True, exist_ok=False)
    sample_set = set(sampled)
    written = 0
    frame_index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index in sample_set:
                stem = f"frame_{frame_index:06d}"
                if not cv2.imwrite(str(image_dir / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise OSError(f"Could not save video frame {frame_index}")
                label_text = "\n".join(frame_rows[frame_index])
                (label_dir / f"{stem}.txt").write_text(label_text + ("\n" if label_text else ""), encoding="utf-8")
                written += 1
            frame_index += 1
        if written != len(sampled):
            raise ValueError(f"Decoded {written} sampled frames; expected {len(sampled)}")
        manifest = {
            "task_id": task_id,
            "source_video": video_path.name,
            "source_video_frames": frame_count,
            "source_fps": fps,
            "image_width": width,
            "image_height": height,
            "stride": args.stride,
            "class_ids": CLASS_IDS,
            "tracks": len(tracks),
            "sampled_images": written,
            "positive_frames": positive_frames,
            "background_frames": len(sampled) - positive_frames,
            "objects": objects,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    except Exception:
        cap.release()
        raise
    cap.release()
    print(f"Wrote YOLO frames and labels under: {DATASET_ROOT / 'train'}")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
