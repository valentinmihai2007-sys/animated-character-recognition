# Invincible character detection

YOLO object detection project for Invincible, Atom Eve, and Omni-Man. The model's
class IDs are defined in `data/invincible_908/data.yaml`:

| ID | Character |
| --- | --- |
| 0 | Invincible |
| 1 | Atom Eve |
| 2 | Omni-Man |

## Setup

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Dataset

The local `data/invincible_908` folder should contain train, validation, and
test splits, each with matching `images` and `labels` folders. The images and
labels are intentionally excluded from Git because the dataset is large and
contains frames from a copyrighted show. Copy your authorized dataset into this
layout before training. Only the small `data.yaml` config is included in the
repository. The local `review_queue.csv` is ignored by Git because it contains
frame-derived proposal metadata. The generated labels are drafts; review
flagged rows before treating the model or its metrics as reliable.

## Train

From the project root, run:

```powershell
python main.py
```

Place the pretrained `yolo11n.pt` file in the project root first; model weights
are intentionally not committed.

By default, this starts from `yolo11n.pt`, runs a short 10-epoch experiment at
416 px, and writes to a new folder under `runs/detect`. Run names cannot silently
reuse an existing folder. To fine-tune from the corrected checkpoint, choose a
new run name and pass its path explicitly:

```powershell
python main.py --weights runs\detect\invincible_908_corrected_v1\weights\best.pt --name invincible_908_hardnegatives_v2
```

To select the separate dataset in `data/invincible`, pass its YAML too:

```powershell
python main.py --data data\invincible\data.yaml --weights runs\detect\invincible_908_corrected_v1\weights\best.pt --name invincible_finetune_v1
```

That dataset currently has 30 training images and 7 images each for validation
and test. Treat its metrics as preliminary. If these images are meant to add
hard negatives, make sure the training split contains side-character examples
with no target boxes, and mix the new reviewed frames with the original
positive training examples before training. Keep evaluation videos separate
from training.

For an annotation-only CVAT image ZIP paired with clean frames, use
`src/import_cvat_subset.py`. It previews the match first and imports only images
listed in the XML when run with `--apply`; frames absent from the XML are
excluded. Example:

```powershell
python src/import_cvat_subset.py "path\to\annotations.zip" "path\to\clean-frames" --dataset data\invincible_908 --split train --subdir cvat_task_subset
```

Review the preview counts and annotations before adding `--apply`. Use
`--skip-empty` when empty XML records may contain intentionally unannotated
targets; those frames will be omitted instead of written as background-only.

Increase epochs and image size only after reviewing labels, preferably on a
CUDA-capable GPU. `best.pt` starts a new fine-tuning run; it does not resume an
interrupted run's optimizer and epoch state.

## Hard-negative review

Sample a new, held-out video into clean frames for CVAT plus a separate preview
and CSV of model detections:

```powershell
python src/review_video.py --source "C:\path\to\held-out-video.mp4" --weights runs\detect\invincible_908_corrected_v1\weights\best.pt
```

The default samples every 0.5 seconds and saves files under
`runs/review/<video-name>_review`. Import the clean `frames` folder into CVAT;
use the `predictions` images and `review_queue.csv` to spot likely false
detections. Annotate every visible target character, leave side characters
unlabelled, and use an empty label only when none of the three targets appears.
Keep all frames from a video together in one split; do not train on a video you
will use to measure final performance.

## Predict

```powershell
python src/predict.py
python src/predict.py --source path\to\image-or-folder
```

The default prediction source is the held-out test images. Results are saved by
Ultralytics under `runs/detect/predict*`. Use `--weights` to select a different
checkpoint and `--conf` to adjust the confidence threshold.
