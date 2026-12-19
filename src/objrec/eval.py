"""Part E: unified evaluation harness for all 4 (problem x method) combinations.

Evaluates:
  - RPS Classical   (69 test images, 3 classes)
  - RPS YOLO        (69 test images, 3 classes + mAP50 / mAP50-95)
  - Cards Classical (520 test images, 52 classes)
  - Cards YOLO      (520 test images, 52 classes + mAP50 / mAP50-95)

Rules enforced:
- Predictors receive ONLY the BGR image pixels (never filenames, order, or labels).
- Model loading happens once before timing; ``with_steps=False`` is used during timed runs.
- Missed detections (``label=None``) are counted as wrong predictions in accuracy,
  macro F1-score (via ``labels=classes``), and confusion matrices.
- YOLO mAP50 and mAP50-95 are computed with Ultralytics' standard object-detection
  evaluation protocol on the test split (all postprocessed detections, not top-1).

Run with:
    uv run objrec-eval
    uv run objrec-eval --split valid   # optional sanity check on valid
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from objrec.config import METHODS, OUTPUTS_DIR, PROBLEMS, Method, Problem, Split
from objrec.data import class_names, data_yaml, load_split
from objrec.interface import get_recognizer
from objrec.yolo.recognizer import load_params, weights_path

MISSED_TOKEN = "<MISSED>"


def _save_confusion_matrix(
    y_true: list[str],
    y_pred: list[str],
    classes: list[str],
    title: str,
    out_png: Path,
    out_csv: Path,
) -> None:
    has_missed = any(p == MISSED_TOKEN for p in y_pred)
    col_labels = [*classes, MISSED_TOKEN] if has_missed else list(classes)
    cm_full = confusion_matrix(y_true, y_pred, labels=col_labels)
    # Keep only rows corresponding to true target classes
    cm = cm_full[: len(classes), :]

    df = pd.DataFrame(cm, index=classes, columns=col_labels)
    df.to_csv(out_csv)

    n_cls = len(classes)
    if n_cls <= 10:
        fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=180)
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(range(len(col_labels)))
        ax.set_yticks(range(n_cls))
        ax.set_xticklabels(col_labels, rotation=30, ha="right", fontsize=10)
        ax.set_yticklabels(classes, fontsize=10)
        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(n_cls):
            for j in range(len(col_labels)):
                val = int(cm[i, j])
                ax.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    color="white" if val > thresh else "black",
                    fontsize=11,
                    fontweight="bold",
                )
    else:
        fig, ax = plt.subplots(figsize=(14, 12.5), dpi=180)
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        ax.set_xticks(range(len(col_labels)))
        ax.set_yticks(range(n_cls))
        ax.set_xticklabels(col_labels, rotation=90, fontsize=7)
        ax.set_yticklabels(classes, fontsize=7)

    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Ground Truth", fontsize=11)
    ax.set_xlabel("Predicted", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def _save_sample_grid(
    records: list[dict],
    rec,
    out_dir: Path,
    prefix: str,
    max_per_kind: int = 4,
) -> None:
    """Save visual grids of correct, misclassified, and missed predictions for the report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    buckets = {
        "correct": [r for r in records if r["pred"] == r["gt"]][:max_per_kind],
        "wrong": [r for r in records if r["pred"] != r["gt"] and r["pred"] != MISSED_TOKEN][:max_per_kind],
        "missed": [r for r in records if r["pred"] == MISSED_TOKEN][:max_per_kind],
    }
    for kind, items in buckets.items():
        if not items:
            continue
        tiles = []
        for item in items:
            img = cv2.imdecode(np.fromfile(item["path"], dtype=np.uint8), cv2.IMREAD_COLOR)
            res = rec.predict(img, with_steps=True)
            # Pick the final visualization step (last step dict entry)
            vis = list(res["steps"].values())[-1] if res["steps"] else img
            if vis.ndim == 2:
                vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
            tile = cv2.resize(vis, (320, 320), interpolation=cv2.INTER_AREA)
            banner = np.full((34, 320, 3), (24, 24, 32), dtype=np.uint8)
            color = (80, 220, 120) if kind == "correct" else (80, 100, 255)
            txt = f"GT: {item['gt']} | Pred: {item['pred']} ({item['conf']:.2f})"
            cv2.putText(banner, txt, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
            tiles.append(np.vstack([banner, tile]))
        grid = np.hstack(tiles)
        cv2.imwrite(str(out_dir / f"{prefix}_{kind}.png"), grid)


def eval_yolo_detection(problem: Problem, split: Split) -> tuple[float, float]:
    """Run Ultralytics standard object-detection evaluation for mAP50 and mAP50-95."""
    from ultralytics import YOLO

    w = weights_path(problem)
    params = load_params(problem)
    model = YOLO(str(w))
    # Ultralytics uses split="val" for validation and split="test" for test
    ul_split = "val" if split == "valid" else split
    metrics = model.val(
        data=str(data_yaml(problem)),
        split=ul_split,
        imgsz=params["imgsz"],
        iou=params["iou"],
        verbose=False,
        plots=False,
    )
    return float(metrics.box.map50), float(metrics.box.map)


def evaluate_one(problem: Problem, method: Method, split: Split, out_dir: Path, run_map: bool = True) -> dict:
    samples = load_split(problem, split)
    classes = class_names(problem)
    rec = get_recognizer(problem, method)
    rec.load()  # Excluded from timing

    y_true: list[str] = []
    y_pred: list[str] = []
    times_ms: list[float] = []
    records: list[dict] = []

    print(f"\n[{problem} | {method}] Evaluating on {split} ({len(samples)} images)...")
    for s in samples:
        img = s.load()
        out = rec.predict(img, with_steps=False)
        pred_lbl = out["label"] if out["label"] is not None else MISSED_TOKEN
        y_true.append(s.label)
        y_pred.append(pred_lbl)
        times_ms.append(out["time_ms"])
        records.append(
            {
                "path": str(s.path),
                "filename": s.path.name,
                "gt": s.label,
                "pred": pred_lbl,
                "conf": round(out["conf"], 4),
                "correct": pred_lbl == s.label,
                "time_ms": round(out["time_ms"], 3),
            }
        )

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))
    missed = sum(1 for p in y_pred if p == MISSED_TOKEN)
    t_arr = np.array(times_ms, dtype=np.float64)

    map50: float | None = None
    map50_95: float | None = None
    if method == "yolo" and run_map:
        print(f"  Computing YOLO mAP50 / mAP50-95 on {split}...")
        map50, map50_95 = eval_yolo_detection(problem, split)

    # Save per-image predictions CSV
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(pred_dir / f"{problem}_{method}_{split}.csv", index=False)

    # Save confusion matrix PNG & CSV
    cm_dir = out_dir / "confusion_matrices"
    cm_dir.mkdir(parents=True, exist_ok=True)
    _save_confusion_matrix(
        y_true,
        y_pred,
        classes,
        title=f"Confusion Matrix — {problem.upper()} ({method.capitalize()}, {split})",
        out_png=cm_dir / f"cm_{problem}_{method}_{split}.png",
        out_csv=cm_dir / f"cm_{problem}_{method}_{split}.csv",
    )

    # Save sample visual grids (correct / wrong / missed)
    _save_sample_grid(records, rec, out_dir / "samples", prefix=f"{problem}_{method}_{split}")

    summary = {
        "problem": problem,
        "method": method,
        "split": split,
        "n_images": len(samples),
        "n_classes": len(classes),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "missed": missed,
        "mean_time_ms": round(float(t_arr.mean()), 2),
        "median_time_ms": round(float(np.median(t_arr)), 2),
        "std_time_ms": round(float(t_arr.std()), 2),
        "map50": round(map50, 4) if map50 is not None else None,
        "map50_95": round(map50_95, 4) if map50_95 is not None else None,
    }
    print(
        f"  -> acc={100 * acc:.2f}%, macro_f1={macro_f1:.4f}, missed={missed}/{len(samples)}, "
        f"time={summary['mean_time_ms']:.2f}±{summary['std_time_ms']:.2f} ms"
        + (f", mAP50={map50:.4f}, mAP50-95={map50_95:.4f}" if map50 is not None else "")
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all 4 (problem x method) models.")
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument("--problems", nargs="+", choices=list(PROBLEMS), default=list(PROBLEMS))
    parser.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    parser.add_argument("--no-map", action="store_true", help="Skip Ultralytics mAP50/mAP50-95 evaluation.")
    parser.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR / "eval")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for problem in args.problems:
        for method in args.methods:
            rows.append(evaluate_one(problem, method, args.split, args.out_dir, run_map=not args.no_map))

    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / f"summary_{args.split}.csv", index=False)
    (args.out_dir / f"summary_{args.split}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print("\n=== Summary ===")
    print(df.to_string(index=False))
    print(f"\nSaved all evaluation artifacts under: {args.out_dir}")


if __name__ == "__main__":
    main()
