"""Part D: choose YOLO inference thresholds (conf, IoU) on the VALID split only.

Selection rule (mirrors the final evaluation protocol of the assignment):
1. Per image, keep boxes with score >= conf, apply NMS with the IoU threshold,
   predict the class of the highest-confidence box; no box = wrong.
2. Maximise valid accuracy, then macro F1 (ties).
3. Among the remaining ties, maximise the fraction of images with exactly one
   box (each image contains exactly one object), i.e. fewest duplicates /
   false positives in the GUI and real-time view.
4. Remaining ties: prefer the conf closest to 0.5 and IoU closest to 0.7
   (Ultralytics default), i.e. the least extreme setting.

The model is run once per image at a low conf with NMS disabled; every
(conf, IoU) pair is then replayed offline with torchvision's batched NMS
(class-aware, like Ultralytics' default).

Usage::

    uv run objrec-yolo-thresholds --problem rps
    uv run objrec-yolo-thresholds --problem cards

Outputs:
    models/yolo_<problem>.json                       chosen thresholds + valid stats
    models/yolo_<problem>_train/threshold_sweep.csv  full sweep (for the report)
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torchvision.ops import batched_nms

from objrec.config import MODELS_DIR, PROBLEMS, Problem
from objrec.data import class_names, load_split
from objrec.yolo.recognizer import DEFAULT_PARAMS, YoloRecognizer, params_path, weights_path

CONF_GRID = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]
IOU_GRID = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
MIN_CONF = min(CONF_GRID)
MISS = "__miss__"


def collect_raw(problem: Problem, imgsz: int) -> tuple[list[dict], list[str]]:
    """Run the model once on every valid image; keep all boxes above MIN_CONF without NMS."""
    from ultralytics import YOLO

    model = YOLO(str(weights_path(problem)))
    samples = load_split(problem, "valid")
    raw, gts = [], []
    for i, s in enumerate(samples, 1):
        res = model.predict(s.load(), conf=MIN_CONF, iou=1.0, imgsz=imgsz, max_det=1000, verbose=False)[0]
        b = res.boxes
        raw.append({"xyxy": b.xyxy.cpu(), "conf": b.conf.cpu(), "cls": b.cls.cpu().long()})
        gts.append(s.label)
        if i % 100 == 0 or i == len(samples):
            print(f"  inference {i}/{len(samples)}")
    return raw, gts


def replay(raw: list[dict], names: list[str], conf: float, iou: float) -> tuple[list[str], np.ndarray]:
    """Apply conf filter + NMS; return top-1 labels and number of boxes kept per image."""
    preds, counts = [], []
    for r in raw:
        m = r["conf"] >= conf
        boxes, scores, cls = r["xyxy"][m], r["conf"][m], r["cls"][m]
        if len(scores) == 0:
            preds.append(MISS)
            counts.append(0)
            continue
        keep = batched_nms(boxes, scores, cls, iou)
        top = keep[scores[keep].argmax()]
        preds.append(names[int(cls[top])])
        counts.append(len(keep))
    return preds, np.array(counts)


def sweep(raw: list[dict], gts: list[str], names: list[str]) -> pd.DataFrame:
    rows = []
    for conf in CONF_GRID:
        for iou in IOU_GRID:
            preds, counts = replay(raw, names, conf, iou)
            rows.append(
                {
                    "conf": conf,
                    "iou": iou,
                    "accuracy": accuracy_score(gts, preds),
                    # macro over the target classes only; a miss is a wrong prediction
                    "macro_f1": f1_score(gts, preds, labels=names, average="macro", zero_division=0),
                    "miss_rate": float(np.mean(counts == 0)),
                    "one_box_rate": float(np.mean(counts == 1)),
                    "multi_box_rate": float(np.mean(counts > 1)),
                    "mean_boxes": float(counts.mean()),
                }
            )
    return pd.DataFrame(rows)


def choose(df: pd.DataFrame) -> pd.Series:
    d = df.copy()
    d["_conf_dist"] = (d["conf"] - 0.5).abs()
    d["_iou_dist"] = (d["iou"] - 0.7).abs()
    d = d.round({"accuracy": 6, "macro_f1": 6, "one_box_rate": 6})
    d = d.sort_values(
        ["accuracy", "macro_f1", "one_box_rate", "_conf_dist", "_iou_dist"],
        ascending=[False, False, False, True, True],
    )
    return df.loc[d.index[0]]


def verify(problem: Problem) -> float:
    """Re-run the real recognizer (Ultralytics NMS) with the saved thresholds on valid."""
    rec = YoloRecognizer(problem)
    samples = load_split(problem, "valid")
    preds = [rec.predict(s.load(), with_steps=False)["label"] or MISS for s in samples]
    return accuracy_score([s.label for s in samples], preds)


def run(problem: Problem, imgsz: int) -> None:
    names = class_names(problem)
    print(f"[{problem}] collecting raw detections on valid ...")
    raw, gts = collect_raw(problem, imgsz)
    df = sweep(raw, gts, names)

    report_dir = MODELS_DIR / f"yolo_{problem}_train"
    report_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(report_dir / "threshold_sweep.csv", index=False, float_format="%.4f")

    best = choose(df)
    default = df[(df.conf == DEFAULT_PARAMS["conf"]) & (df.iou == DEFAULT_PARAMS["iou"])].iloc[0]
    params = {
        "conf": float(best.conf),
        "iou": float(best.iou),
        "imgsz": imgsz,
        "selected_on": "valid",
        "valid": {k: round(float(best[k]), 4) for k in ("accuracy", "macro_f1", "miss_rate", "one_box_rate", "mean_boxes")},
    }
    params_path(problem).write_text(json.dumps(params, indent=2) + "\n")

    cols = ["conf", "iou", "accuracy", "macro_f1", "miss_rate", "one_box_rate", "mean_boxes"]
    print(f"\nTop settings on valid:\n{df.sort_values(['accuracy', 'macro_f1', 'one_box_rate'], ascending=False)[cols].head(8).to_string(index=False)}")
    print(f"\nUltralytics default (conf=0.25, iou=0.7): acc={default.accuracy:.4f} f1={default.macro_f1:.4f} one_box={default.one_box_rate:.4f}")
    print(f"Chosen: conf={best.conf}, iou={best.iou} -> acc={best.accuracy:.4f} f1={best.macro_f1:.4f} one_box={best.one_box_rate:.4f}")

    acc = verify(problem)
    print(f"Check with YoloRecognizer on valid: acc={acc:.4f} (sweep said {best.accuracy:.4f})")
    print(f"Saved -> {params_path(problem)}")


def main() -> None:
    p = argparse.ArgumentParser(description="Select YOLO conf/IoU thresholds on the valid split.")
    p.add_argument("--problem", choices=PROBLEMS, required=True)
    p.add_argument("--imgsz", type=int, default=DEFAULT_PARAMS["imgsz"])
    a = p.parse_args()
    run(a.problem, a.imgsz)


if __name__ == "__main__":
    main()
