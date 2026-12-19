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

Train-only "webcam" augmentation (blur, noise, JPEG, colour, glare; see ``augment.py``), written
to separate files so the baseline model is never overwritten::

    uv run objrec-train-yolo --problem cards --augment webcam

Outputs:
    models/yolo_<problem>.pt          best checkpoint (by valid fitness)
    models/yolo_<problem>_train/      args.yaml, results.csv, curves (for the report)
    (with --augment webcam: models/yolo_<problem>_webcam.pt and models/yolo_<problem>_webcam_train/)
"""

from __future__ import annotations

import argparse
import shutil

from objrec.config import MODELS_DIR, OUTPUTS_DIR, PROBLEMS
from objrec.data import data_yaml

AUGMENTS = ("none", "webcam")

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
    augment: str = "none",
    fraction: float = 1.0,
    select: str = "best",
) -> None:
    from ultralytics import YOLO

    cfg = DEFAULTS[problem]
    tag = "" if augment == "none" else f"_{augment}"  # variants never overwrite the baseline files
    run_name = name or f"yolo_{problem}{tag}"
    extra: dict = {}
    if augment == "webcam":
        from objrec.yolo.augment import WEBCAM_HYP, make_trainer

        extra = dict(trainer=make_trainer(), **WEBCAM_HYP)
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
        fraction=fraction,
        **extra,
    )

    save_dir = yolo.trainer.save_dir
    # "best" = highest valid fitness. "last" = final epoch: a data-independent rule, used when the
    # clean valid split is saturated (100 %) and so cannot rank the checkpoints of a harder run.
    best = save_dir / "weights" / ("last.pt" if select == "last" else "best.pt")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_weights = MODELS_DIR / f"yolo_{problem}{tag}.pt"
    shutil.copy2(best, out_weights)

    report_dir = MODELS_DIR / f"yolo_{problem}{tag}_train"
    report_dir.mkdir(exist_ok=True)
    for fname in ARTIFACTS:
        if (save_dir / fname).is_file():
            shutil.copy2(save_dir / fname, report_dir / fname)

    print(f"\nSaved weights -> {out_weights}")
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
    p.add_argument("--augment", choices=AUGMENTS, default="none", help="extra train-only augmentation preset")
    p.add_argument("--select", choices=("best", "last"), default="best", help="which checkpoint to export")
    p.add_argument("--fraction", type=float, default=1.0, help="use only this fraction of train (smoke tests)")
    a = p.parse_args()
    if a.batch.is_integer():  # 16 -> int; 0.7 stays a GPU-memory fraction
        a.batch = int(a.batch)
    train(a.problem, a.model, a.epochs, a.imgsz, a.batch, a.device, a.patience, a.workers, name=a.name, augment=a.augment, fraction=a.fraction, select=a.select)


if __name__ == "__main__":
    main()
