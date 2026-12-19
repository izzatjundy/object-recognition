"""Part D: mAP50 and mAP50-95 of the fine-tuned YOLO models on the TEST split.

Uses Ultralytics' standard detection evaluation (all detections after the
standard post-processing, conf=0.001, NMS IoU=0.7, no one-box-per-image limit),
as the assignment requires. These numbers evaluate detection only; recognition
accuracy / macro F1 come from the shared evaluation harness.

The test split is for final scoring only, so this refuses to run unless
``--final`` is given. Run it once, after every method and threshold is frozen::

    uv run objrec-yolo-map --problem rps --final
    uv run objrec-yolo-map --problem cards --final

Output: models/yolo_<problem>_train/test_map.json (+ PR curves / confusion matrix in outputs/runs/)
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime

from objrec.config import MODELS_DIR, OUTPUTS_DIR, PROBLEMS, Problem
from objrec.data import data_yaml
from objrec.yolo.recognizer import load_params, weights_path


def evaluate(problem: Problem) -> dict:
    from ultralytics import YOLO

    model = YOLO(str(weights_path(problem)))
    imgsz = load_params(problem)["imgsz"]
    m = model.val(
        data=str(data_yaml(problem)),
        split="test",
        imgsz=imgsz,
        batch=16,
        conf=0.001,  # standard mAP protocol: keep (almost) all detections
        iou=0.7,
        plots=True,
        project=str(OUTPUTS_DIR / "runs"),
        name=f"yolo_{problem}_test",
        exist_ok=True,
        verbose=False,
    )
    names = model.names
    result = {
        "problem": problem,
        "split": "test",
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": {"conf": 0.001, "iou": 0.7, "imgsz": imgsz},
        "mAP50": round(float(m.box.map50), 4),
        "mAP50_95": round(float(m.box.map), 4),
        "precision": round(float(m.box.mp), 4),
        "recall": round(float(m.box.mr), 4),
        "per_class_mAP50_95": {names[int(c)]: round(float(v), 4) for c, v in zip(m.box.ap_class_index, m.box.maps[m.box.ap_class_index])},
    }

    report_dir = MODELS_DIR / f"yolo_{problem}_train"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "test_map.json").write_text(json.dumps(result, indent=2) + "\n")
    for fname in ("BoxPR_curve.png", "confusion_matrix_normalized.png"):
        src = m.save_dir / fname
        if src.is_file():
            shutil.copy2(src, report_dir / f"test_{fname}")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Final YOLO mAP50 / mAP50-95 on the test split.")
    p.add_argument("--problem", choices=PROBLEMS, required=True)
    p.add_argument("--final", action="store_true", help="confirm that methods and thresholds are frozen")
    a = p.parse_args()
    if not a.final:
        p.error("the test split is for the final evaluation only; re-run with --final once everything is frozen")
    r = evaluate(a.problem)
    print(f"\n[{a.problem}] TEST  mAP50={r['mAP50']:.4f}  mAP50-95={r['mAP50_95']:.4f}  P={r['precision']:.4f}  R={r['recall']:.4f}")
    print(f"Saved -> {MODELS_DIR / f'yolo_{a.problem}_train' / 'test_map.json'}")


if __name__ == "__main__":
    main()
