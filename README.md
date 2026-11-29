# Animation character detection

A Python object detection project built with Ultralytics YOLO. It detects three
characters from the series *Invincible*: Invincible, Atom Eve, and Omni-Man.

| Class ID | Character |
| --- | --- |
| 0 | Invincible |
| 1 | Atom Eve |
| 2 | Omni-Man |

## Project structure

- `main.py` starts training; the main training and prediction logic lives in
  `src/train.py` and `src/predict.py`.
- `src/review_video.py` samples video frames and creates prediction previews for
  hard-negative review.
- `src/import_cvat_annotations.py`, `src/import_cvat_subset.py`, and
  `src/import_cvat_video.py` convert CVAT exports into YOLO labels and dataset
  files.
- `src/check_images.py`, `src/check_splits.py`, `src/dataset_check.py`,
  `src/inspect_dataset.py`, `src/validate_labels.py`, and
  `src/visualise_labels.py` help inspect and validate the dataset.
- `src/create_split.py` contains the fixed image IDs used for the original
  train/validation/test split. It is a one-time historical utility, not a
  general splitter for the current dataset. `src/overfit_test.py` and
  `src/yolo_test.py` are optional experiments outside the normal workflow.
- `data/invincible_908/data.yaml` defines the dataset layout. The images,
  labels and training outputs are local and excluded from Git. The preferred
  checkpoint is tracked under `models/`.

## Recommended model and current status

The preferred model checkpoint is included at
`models/invincible_908_corrected_v1_best.pt`. It gave the best practical results
in the project's video experiments. The dataset, source footage, and generated
training runs remain excluded from Git. A fresh clone can run inference with
the included checkpoint after you provide an image or video. The local dataset
is needed for evaluation and training.

The project is a learning prototype, not a production detector. It can still
misidentify side characters that look similar to the target characters. Raising
the confidence threshold can reduce weak detections, but may also miss valid
characters.

## Evaluation snapshot

The preferred checkpoint was evaluated on the project test split (60 images, 20
per class). Results from that run:

| Class | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| Invincible | 0.948 | 0.917 | 0.978 | 0.866 |
| Atom Eve | 0.963 | 0.900 | 0.980 | 0.865 |
| Omni-Man | 0.844 | 0.900 | 0.835 | 0.577 |
| Overall | 0.918 | 0.906 | 0.931 | 0.769 |

These are object-detection metrics, not a general accuracy percentage. The test
set is small and was used to compare project experiments, so treat the numbers
as an exploratory snapshot rather than an independent benchmark or a guarantee
of video performance.

## Setup

From the project root, create and activate a virtual environment, then install
dependencies:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Dataset and model files

Training expects a local `data/invincible_908` folder containing `train`, `val`,
and `test` splits with corresponding `images` and `labels` folders. Dataset
images and labels are excluded from Git. The repository includes only the small
`data/invincible_908/data.yaml` configuration; supply the dataset locally before
training or evaluation.

The preferred fine-tuned checkpoint is included at
`models/invincible_908_corrected_v1_best.pt`. Other model weights and generated
training runs are excluded. For a fresh training run from the pretrained base,
place `yolo11n.pt` in the project root. To fine-tune from the preferred model,
use the included checkpoint path shown below.

## Train

From the project root, run:

```powershell
python main.py
```

By default, this starts a new 10-epoch experiment from `yolo11n.pt` at 416 px
and writes to a new folder under `runs/detect`. It does not automatically start
from a previous training run. To fine-tune from the preferred checkpoint, give
its path and a new run name explicitly:

```powershell
python main.py --weights models\invincible_908_corrected_v1_best.pt --name invincible_908_finetune_v1
```

`best.pt` starts a new fine-tuning run; it does not resume an interrupted run's
optimizer and epoch state. Run names cannot silently reuse an existing output
folder.

### Earlier hard-negative experiment

An earlier separate hard-negative dataset was recorded as having 30 training
images and 7 images each for validation and test. Its results were preliminary,
and later experiments from that line were not preferred over `corrected_v1`.
This history is included to show the experiments tried; it does not claim that
every hard-negative run improved the detector.

### Fine-tuning with hard negatives

Use hard negatives to teach the detector that lookalike side characters are not
targets. Keep their frames in the training split, and mix them with positive
training images containing Invincible, Atom Eve, and Omni-Man. Do not train on a
video that you plan to use for final evaluation.

1. **Choose a training video.** Pick footage that is separate from your
   validation/test material. Sample frames and generate prediction previews:

   ```powershell
   python src/review_video.py --source "C:\path\to\training-video.mp4" --weights models\invincible_908_corrected_v1_best.pt
   ```

   The clean frames and prediction previews are saved under
   `runs/review/<video-name>_review`. Upload the clean `frames` folder to CVAT.
   Use the prediction previews and `review_queue.csv` to prioritize likely
   false positives; review each selected frame rather than trusting predictions
   as labels.

2. **Annotate the frames in CVAT.** Draw boxes for every visible target
   character. A frame with only side characters should have no target boxes; a
   frame with a target and side characters should box the target and leave the
   side characters unboxed. Check empty frames carefully so a missed target is
   not accidentally marked as background.

3. **Preview and import the CVAT annotations.** Export the task as a CVAT for
   images 1.1 annotation ZIP. Pair it with the matching clean frames folder.
   First preview the matches and counts:

   ```powershell
   python src/import_cvat_subset.py "C:\path\to\annotations.zip" "runs\review\my-video_review\frames" --dataset data\invincible_908 --split train --subdir hardneg_my_video
   ```

   If the preview is correct, run the same command again with `--apply` added.
   Leave out `--skip-empty` when the empty CVAT annotations are intentional
   hard negatives: the importer writes empty YOLO label files for those frames.
   Use `--skip-empty` only to omit empty records that may be incomplete or
   unreviewed. Keep the imported frames under the training split; do not add
   training-video frames to `val` or `test`.

4. **Review the resulting training data.** Confirm the imported images and
   labels are in `data/invincible_908/train/images/hardneg_my_video` and
   `data/invincible_908/train/labels/hardneg_my_video`. Visually inspect the
   boxes and confirm truly negative frames have empty labels. Keep the existing
   positive examples in the training split so the model continues learning the
   target characters as well as the side-character negatives.

5. **Fine-tune from the preferred checkpoint.** Use the dataset configuration
   that includes the original training images and the imported hard negatives.
   With the project's default `data/invincible_908/data.yaml`, the imported
   training subfolder is included in the training images. Start a new run with
   an explicit checkpoint and unique run name:

   ```powershell
   python main.py --data data\invincible_908\data.yaml --weights models\invincible_908_corrected_v1_best.pt --name invincible_908_hardnegatives_v2
   ```

   The default remains 10 epochs at 416 px. Choose a different unused name for
   each experiment. This fine-tunes weights; it does not resume the earlier
   run's optimizer state.

6. **Evaluate before choosing the new model.** Compare it with `corrected_v1`
   using the same untouched test split and image size, then inspect predictions
   on a separate video that was not used to select training frames. Check false
   positives and missed detections for each character, especially Omni-Man,
   before deciding whether to keep the new checkpoint as your preferred model.
   A lower confidence threshold can change the number of detections, so compare
   models at the same threshold too.

## Predict

The prediction script defaults to the included preferred checkpoint and the held-
out test images. You can pass an image, folder, or video:

```powershell
python src/predict.py
python src/predict.py --source "C:\path\to\your-video.mp4"
```

The default confidence threshold is 0.50. To select a checkpoint or threshold
explicitly:

```powershell
python src/predict.py --source "C:\path\to\your-video.mp4" --weights models\invincible_908_corrected_v1_best.pt --conf 0.50
```

Ultralytics saves prediction results under a new folder in `runs/detect`. A
higher confidence threshold may reduce false detections, but can also suppress
valid detections.

## License

The project source code is licensed under the GNU Affero General Public License
v3.0
(AGPL-3.0); see `LICENSE`. This license applies to this project's source code.
It does not grant rights to third-party show footage, datasets, or pretrained
weights.
or other assets that are not included here. Ultralytics and other dependencies
have their own license terms.

## Git and media

Dataset images, source video, CVAT archives, and generated training runs are
kept out of Git. The preferred fine-tuned checkpoint is the only model weight
included. The AGPL-3.0 license covers the project source code; it does not by
itself grant rights to third-party footage, datasets, or other assets. The
checkpoint is included as a project artifact, and any rights applying to its
training material remain separate.
