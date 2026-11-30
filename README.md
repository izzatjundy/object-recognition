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
| `yolo_rps.pt`, `yolo_rps.json` | YOLO weights + thresholds for rock-paper-scissors (_TODO_) |
| `yolo_cards.pt`, `yolo_cards.json` | YOLO weights + thresholds for playing cards (_TODO_) |
| `rps_classical.joblib` | HOG + SVM classifier for rock-paper-scissors (_TODO_) |

_TODO: download links if the weights are too large for the repo._

### Retraining YOLO (optional)

The program runs with the provided weights. To reproduce them:

```bash
uv run objrec-train-yolo --problem cards
uv run objrec-train-yolo --problem rps
```

Training on a GPU is recommended. [`notebooks/train_yolo_kaggle.ipynb`](notebooks/train_yolo_kaggle.ipynb) runs both trainings on Kaggle (GPU T4).

## Usage

```bash
uv run pytest        # run unit tests
```

_TODO: GUI, evaluation, real-time commands._

## Project structure

```
src/objrec/
  config.py          paths, class/problem constants
  data.py            dataset loader (train/valid/test, YOLO labels)
  interface.py       shared Recognizer interface + get_recognizer() factory
  rps/classical.py   Part B: classical rock-paper-scissors
  cards/classical.py Part C: classical playing cards
  yolo/recognizer.py Part D: YOLO inference wrapper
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
