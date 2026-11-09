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

This runs a 10-epoch pilot at 416 px for CPU compatibility. It uses `yolo11n.pt`
and writes output to `runs/detect/invincible_908_pilot`; the best weights are at
`runs/detect/invincible_908_pilot/weights/best.pt`. Increase epochs and image
size for a final training run after reviewing labels, preferably on a CUDA GPU.

## Predict

```powershell
python src/predict.py
python src/predict.py --source path\to\image-or-folder
```

The default prediction source is the held-out test images. Results are saved by
Ultralytics under `runs/detect/predict*`. Use `--weights` to select a different
checkpoint and `--conf` to adjust the confidence threshold.
