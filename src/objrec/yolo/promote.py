"""Part D: make a retrained YOLO variant the active model, keeping the baseline.

Training with ``--augment webcam`` writes ``models/yolo_<problem>_webcam.pt`` and
``models/yolo_<problem>_webcam_train/`` next to the baseline, so nothing is
overwritten. This script switches the project to the variant::

    uv run objrec-yolo-promote --problem cards --variant webcam
    uv run objrec-yolo-promote --problem cards --revert        # go back to the baseline

What ``promote`` does:
1. copies the baseline (``yolo_<p>.pt``, ``yolo_<p>.json``, ``yolo_<p>_train/``) into
   ``models/baseline/`` (an existing backup is never overwritten);
2. moves the variant weights to ``yolo_<p>.pt`` and its training logs to ``yolo_<p>_train/``;
3. deletes the old ``yolo_<p>.json``: its thresholds belonged to the old weights.
   Run ``uv run objrec-yolo-thresholds --problem <p>`` next (valid split only).
"""

from __future__ import annotations

import argparse
import shutil

from objrec.config import MODELS_DIR, PROBLEMS

BACKUP = MODELS_DIR / "baseline"


def _files(problem: str, tag: str = "") -> tuple:
    return (
        MODELS_DIR / f"yolo_{problem}{tag}.pt",
        MODELS_DIR / f"yolo_{problem}{tag}_train",
    )


def promote(problem: str, variant: str) -> None:
    new_pt, new_dir = _files(problem, f"_{variant}")
    if not new_pt.is_file():
        raise SystemExit(f"{new_pt} not found. Extract the Kaggle output (yolo_models_webcam.zip) into the repo root first.")
    pt, train_dir = _files(problem)
    js = MODELS_DIR / f"yolo_{problem}.json"

    BACKUP.mkdir(exist_ok=True)
    if (BACKUP / pt.name).exists():
        print(f"Backup already exists in {BACKUP}, keeping it as is.")
    else:
        for src in (pt, js):
            if src.is_file():
                shutil.copy2(src, BACKUP / src.name)
        if train_dir.is_dir():
            shutil.copytree(train_dir, BACKUP / train_dir.name)
        print(f"Baseline backed up -> {BACKUP}")

    shutil.move(str(new_pt), str(pt))
    if train_dir.is_dir():
        shutil.rmtree(train_dir)  # incl. the baseline's test_map.json: it does not describe the new weights
    if new_dir.is_dir():
        shutil.move(str(new_dir), str(train_dir))
    js.unlink(missing_ok=True)
    print(f"Active model for '{problem}' is now the '{variant}' variant.")
    print(f"Next: uv run objrec-yolo-thresholds --problem {problem}")


def revert(problem: str) -> None:
    pt, train_dir = _files(problem)
    js = MODELS_DIR / f"yolo_{problem}.json"
    if not (BACKUP / pt.name).is_file():
        raise SystemExit(f"No backup in {BACKUP}: nothing to revert to.")
    shutil.copy2(BACKUP / pt.name, pt)
    if (BACKUP / js.name).is_file():
        shutil.copy2(BACKUP / js.name, js)
    if (BACKUP / train_dir.name).is_dir():
        if train_dir.is_dir():
            shutil.rmtree(train_dir)
        shutil.copytree(BACKUP / train_dir.name, train_dir)
    print(f"Restored the baseline '{problem}' model from {BACKUP}.")


def main() -> None:
    p = argparse.ArgumentParser(description="Switch a problem to a retrained YOLO variant (or back to the baseline).")
    p.add_argument("--problem", choices=PROBLEMS, required=True)
    p.add_argument("--variant", default="webcam", help="suffix of the variant files, e.g. webcam")
    p.add_argument("--revert", action="store_true", help="restore the backed-up baseline instead")
    a = p.parse_args()
    revert(a.problem) if a.revert else promote(a.problem, a.variant)


if __name__ == "__main__":
    main()
