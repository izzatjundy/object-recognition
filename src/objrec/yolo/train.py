"""Part D: fine-tune a general pretrained YOLO model on the official train split.

Data usage (assignment rules):
* Weights are updated on ``train`` only (augmentation is applied there only).
* ``valid`` is only used by Ultralytics to score each epoch and pick the best
  checkpoint (``best.pt``) / early-stop: model & checkpoint selection, allowed.
* ``test`` is not touched here.

Usage::

    uv run objrec-train-yolo --problem rps
    uv run objrec-train-yolo --problem cards --model yolo11s.pt --epochs 100

On Colab / Kaggle (GPU), after uploading the dataset zip::

    !pip install -q uv
    !git clone <repo-url> && cd object-recognition && uv sync
    !unzip -q /content/drive/MyDrive/IF4073-Tugas4-Dataset.zip -d /content/data
    !cd object-recognition && OBJREC_DATA_DIR=/content/data uv run objrec-train-yolo --problem cards

Outputs:
    models/yolo_<problem>.pt          best checkpoint (by valid fitness)
    models/yolo_<problem>_train/      args.yaml, results.csv, curves (for the report)
"""

from __future__ import annotations

import argparse
import shutil

from objrec.config import MODELS_DIR, OUTPUTS_DIR, PROBLEMS
from objrec.data import data_yaml
from objrec.yolo.recognizer import weights_path

# Per-problem defaults. YOLO11 (not the NMS-free YOLO26) is used so the IoU
# threshold remains a real, tunable inference parameter.
DEFAULTS = {
    "rps": dict(
        model="yolo11s.pt",
        epochs=100,
        imgsz=640,
        fliplr=0.5,  # left/right hands are equally valid gestures
    ),
    "cards": dict(
        model="yolo11s.pt",
        epochs=100,
        imgsz=640,
        fliplr=0.0,  # mirroring turns rank/suit indices into glyphs that never occur
    ),
}

ARTIFACTS = ("args.yaml", "results.csv", "results.png", "confusion_matrix_normalized.png", "BoxPR_curve.png")


def train(
    problem: str,
    model: str | None = None,
    epochs: int | None = None,
    imgsz: int | None = None,
    batch: float = 16,
    device: str | None = None,
    patience: int = 25,
    workers: int = 4,
    seed: int = 4073,
    name: str | None = None,
) -> None:
    from ultralytics import YOLO

    cfg = DEFAULTS[problem]
    run_name = name or f"yolo_{problem}"
    yolo = YOLO(model or cfg["model"])  # general COCO-pretrained weights
    yolo.train(
        data=str(data_yaml(problem)),
        epochs=epochs or cfg["epochs"],
        imgsz=imgsz or cfg["imgsz"],
        batch=batch,
        device=device,
        patience=patience,
        workers=workers,
        seed=seed,
        deterministic=True,
        fliplr=cfg["fliplr"],
        project=str(OUTPUTS_DIR / "runs"),
        name=run_name,
        exist_ok=True,
        plots=True,
    )

    save_dir = yolo.trainer.save_dir
    best = save_dir / "weights" / "best.pt"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, weights_path(problem))

    report_dir = MODELS_DIR / f"yolo_{problem}_train"
    report_dir.mkdir(exist_ok=True)
    for fname in ARTIFACTS:
        if (save_dir / fname).is_file():
            shutil.copy2(save_dir / fname, report_dir / fname)

    print(f"\nSaved weights -> {weights_path(problem)}")
    print(f"Saved training logs -> {report_dir}")


def main() -> None:
    p = argparse.ArgumentParser(description="Fine-tune YOLO on the official train split.")
    p.add_argument("--problem", choices=PROBLEMS, required=True)
    p.add_argument("--model", help="pretrained weights, e.g. yolo11n.pt / yolo11s.pt (default per problem)")
    p.add_argument("--epochs", type=int)
    p.add_argument("--imgsz", type=int)
    p.add_argument("--batch", type=float, default=16, help="batch size, or -1 / 0.x for auto")
    p.add_argument("--device", help="'0' for GPU 0, 'cpu', etc. (default: auto)")
    p.add_argument("--patience", type=int, default=25, help="early-stop patience on valid fitness")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--name", help="run name under outputs/runs/")
    a = p.parse_args()
    if a.batch.is_integer():  # 16 -> int; 0.7 stays a GPU-memory fraction
        a.batch = int(a.batch)
    train(a.problem, a.model, a.epochs, a.imgsz, a.batch, a.device, a.patience, a.workers, name=a.name)


if __name__ == "__main__":
    main()
