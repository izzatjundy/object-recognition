"""Bonus F: score the saved webcam snapshots (self-collected images), per condition.

``objrec-realtime`` saves ``<stamp>_raw.jpg`` plus a line in ``outputs/realtime/log.jsonl``.
Press ``e`` in the app to type the true label before saving, so each line has ``expected``.
This script re-runs a YOLO model on every labelled snapshot and reports accuracy per
problem and per condition. These are SELF-COLLECTED images: report them separately
from the official test split (assignment rule E.4).

Compare two models on the SAME snapshots (e.g. before / after retraining)::

    uv run objrec-selftest                              # active models in models/
    uv run objrec-selftest --models-dir models/baseline # the backed-up baseline

Rule: top-confidence box after the valid-chosen thresholds; no box = wrong.
Output: a table on screen and ``<log dir>/selftest_<models-dir name>.csv``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from objrec.config import MODELS_DIR, OUTPUTS_DIR, PROBLEMS
from objrec.data import imread
from objrec.yolo.recognizer import DEFAULT_PARAMS


def run(log: Path, models_dir: Path) -> pd.DataFrame:
    from ultralytics import YOLO

    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if r.get("expected")]
    if not rows:
        raise SystemExit(f"No labelled snapshots in {log}. Press 'e' in objrec-realtime to set the true label, then 's'.")

    models, params = {}, {}
    out = []
    for r in rows:
        prob = r["problem"]
        if prob not in models:
            models[prob] = YOLO(str(models_dir / f"yolo_{prob}.pt"))
            params[prob] = dict(DEFAULT_PARAMS)
            jp = models_dir / f"yolo_{prob}.json"
            if jp.is_file():
                params[prob].update(json.loads(jp.read_text()))
        raw = log.parent / prob / r["condition"] / f"{r['time']}_raw.jpg"
        if not raw.is_file():
            print(f"missing {raw}")
            continue
        prm = params[prob]
        res = models[prob].predict(imread(raw), conf=prm["conf"], iou=prm["iou"], imgsz=prm["imgsz"], verbose=False)[0]
        if res.boxes is not None and len(res.boxes):
            k = int(res.boxes.conf.argmax())
            pred, conf = res.names[int(res.boxes.cls[k])], float(res.boxes.conf[k])
        else:
            pred, conf = None, 0.0
        out.append(
            dict(problem=prob, condition=r["condition"], file=raw.name, expected=r["expected"], predicted=pred,
                 conf=round(conf, 3), correct=pred is not None and pred.lower() == r["expected"].lower(), note=r.get("note", ""))
        )
    return pd.DataFrame(out)


def main() -> None:
    p = argparse.ArgumentParser(description="Accuracy of YOLO on the saved webcam snapshots.")
    p.add_argument("--log", type=Path, default=OUTPUTS_DIR / "realtime" / "log.jsonl")
    p.add_argument("--models-dir", type=Path, default=MODELS_DIR, help="folder with yolo_<problem>.pt/.json")
    a = p.parse_args()
    df = run(a.log, a.models_dir)
    csv = a.log.parent / f"selftest_{a.models_dir.resolve().name}.csv"
    df.to_csv(csv, index=False)
    for prob in PROBLEMS:
        d = df[df.problem == prob]
        if d.empty:
            continue
        print(f"\n== {prob}: {int(d.correct.sum())}/{len(d)} correct ({d.correct.mean():.1%}), "
              f"{int(d.predicted.isna().sum())} missed")
        print(d.groupby("condition").correct.agg(correct="sum", total="count", accuracy="mean").round(3).to_string())
        wrong = d[~d.correct]
        if len(wrong):
            print("wrong:", ", ".join(f"{r.expected}->{r.predicted}" for r in wrong.itertuples()))
    print(f"\nSaved -> {csv}")


if __name__ == "__main__":
    main()
