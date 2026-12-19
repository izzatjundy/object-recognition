# object-recognition

Tugas 4 IF4073 Pemrosesan Citra Digital: recognition of **rock-paper-scissors gestures** (3 classes) and **playing cards** (52 classes), each solved with a **classical** pipeline and a fine-tuned **YOLO** detector, all accessible from one Python GUI.

> Work in progress. Sections marked _TODO_ get filled in as parts are finished.

## Requirements

- [uv](https://docs.astral.sh/uv/) (dependency and environment manager)
- Python 3.12 (uv installs it automatically if missing)
- Main libraries: OpenCV, NumPy, scikit-image, scikit-learn, Ultralytics YOLO (PyTorch). Exact versions are pinned in `uv.lock`.

## Installation

```bash
git clone <repo-url>
cd object-recognition
uv sync
```

### Dataset

Download the official `IF4073-Tugas4-Dataset.zip` and extract it into `data/` so that
`data/rock-paper-scissors/data.yaml` and `data/playing-cards/data.yaml` exist. Then check it:

```bash
uv run objrec-check-data
```

To use a dataset stored elsewhere, set the `OBJREC_DATA_DIR` environment variable.

### Models

Trained artifacts live in `models/`:

| File | Description |
|---|---|
| `yolo_rps.pt`, `yolo_rps.json` | YOLO11s fine-tuned on rock-paper-scissors + conf/IoU thresholds chosen on valid |
| `yolo_cards.pt`, `yolo_cards.json` | YOLO11s fine-tuned on playing cards + conf/IoU thresholds chosen on valid |
| `rps_classical.joblib` | Classical rock-paper-scissors models: skin model, HOG window SVMs, HOG gesture SVMs |
| `cards_classical.joblib` | Classical playing-card templates (52 full + 52 corner NCC templates, suit redness threshold, fusion weights) |
| `yolo_*_train/` | Training logs, curves and threshold sweeps (for the report) |

_TODO: download links if the weights are too large for the repo._

### Retraining YOLO (optional)

The program runs with the provided weights. To reproduce them:

```bash
uv run objrec-train-yolo --problem cards
uv run objrec-train-yolo --problem rps
```

Training on a GPU is recommended. [`notebooks/train_yolo_kaggle.ipynb`](notebooks/train_yolo_kaggle.ipynb) runs both trainings on Kaggle (GPU T4). Thresholds are then chosen on the valid split:

```bash
uv run objrec-yolo-thresholds --problem cards
uv run objrec-yolo-thresholds --problem rps
```

#### Cards model robust to webcam images (optional)

The card dataset is synthetic and sharp, so the baseline model confuses suits on real webcam frames. A second model is trained with extra **train-only** augmentation (blur, low resolution, noise, JPEG, colour, glare; see `src/objrec/yolo/augment.py`). It is written next to the baseline and never overwrites it:

```bash
uv run python -m objrec.yolo.augment --problem cards     # preview of the augmentation
uv run objrec-train-yolo --problem cards --augment webcam --select last --epochs 60 --patience 60
uv run objrec-yolo-promote --problem cards --variant webcam   # make it the active model (baseline kept in models/baseline/)
uv run objrec-yolo-thresholds --problem cards                 # thresholds on valid, again
```

Kaggle notebook: [`notebooks/train_yolo_cards_webcam_kaggle.ipynb`](notebooks/train_yolo_cards_webcam_kaggle.ipynb).

### Retraining the classical rock-paper-scissors models (optional)

```bash
uv run objrec-train-rps          # ~10 min on CPU; resumes from outputs/rps_cache/ if interrupted
uv run objrec-train-rps --fresh  # retrain every stage from scratch
```

### Retraining the classical playing-cards templates (optional)

```bash
uv run objrec-train-cards        # builds 52 templates on train, tunes fusion weights on valid
```

## Usage

```bash
uv run objrec-gui                              # launch the PySide6 desktop GUI (all 4 methods)
uv run objrec-eval --split test                # run full Part E evaluation on test sets (69 RPS + 520 Cards)
uv run objrec-realtime                         # real-time YOLO from the webcam (bonus)
uv run objrec-yolo-map --problem rps --final   # YOLO mAP50 / mAP50-95 on the test split
uv run objrec-yolo-map --problem cards --final
uv run objrec-selftest                         # YOLO accuracy on the saved webcam snapshots (self-collected, reported separately)
uv run pytest                                  # run unit tests
```

Real-time keys: `r`/`c` switch problem, `n` cycles the test-condition label, `e` types the true label (shown as OK / WRONG), `s` saves a snapshot, `v` records a clip, `q` quits. Snapshots go to `outputs/realtime/<problem>/<condition>/` with a `log.jsonl` of detections.

## Project structure

```
src/objrec/
  config.py          paths, class/problem constants
  data.py            dataset loader (train/valid/test, YOLO labels)
  interface.py       shared Recognizer interface + get_recognizer() factory
  rps/features.py    Part B: skin model, HOG window features, box utilities
  rps/train.py       Part B: training (train split) + fusion weight (valid split)
  rps/classical.py   Part B: classical rock-paper-scissors recognizer
  cards/classical.py Part C: classical playing cards
  yolo/train.py      Part D: YOLO fine-tuning
  yolo/thresholds.py Part D: conf/IoU selection on valid
  yolo/recognizer.py Part D: YOLO inference wrapper
  yolo/evaluate_map.py Part D: mAP50 / mAP50-95 on test (final run only)
  yolo/augment.py    Part D: train-only webcam augmentation
  yolo/promote.py    Part D: switch to a retrained variant (keeps the baseline)
  yolo/realtime.py   Bonus F: real-time webcam detection
  yolo/selftest.py   Bonus F: accuracy on saved webcam snapshots
models/              trained weights, classifiers, templates, thresholds
data/                dataset (git-ignored)
tests/
```

### Shared interface

Every method exposes the same call, used by both the GUI and the evaluation harness:

```python
from objrec import get_recognizer
from objrec.data import imread

rec = get_recognizer("rps", "classical")   # problem: "rps" | "cards", method: "classical" | "yolo"
out = rec.predict(imread("some.jpg"))
# {"label": "rock" | None, "conf": float, "steps": {name: image}, "time_ms": float}
```

`time_ms` covers preprocessing and inference only. Model loading is excluded. `label=None` means a missed detection and is counted as wrong. Pass `with_steps=False` to skip the visualisations during evaluation.

### Dataset usage rules

- **train**: the only split used to fit classifiers, build templates and train YOLO (augmentation allowed here only).
- **valid**: only for choosing methods, parameters and thresholds.
- **test**: only for final scoring. Predictors receive pixels only, never filenames or labels.
