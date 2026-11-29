"""Dataset loader for the official IF4073 Tugas 4 archive.

Each problem folder (``rock-paper-scissors`` / ``playing-cards``) contains a
``data.yaml`` with the class names and YOLO-format labels split into
train/valid/test. Both common Roboflow layouts are supported:

    <problem>/train/images/*.jpg   + <problem>/train/labels/*.txt
    <problem>/images/train/*.jpg   + <problem>/labels/train/*.txt

Rules from the assignment that this module helps enforce:
* ``train`` is the only split used for fitting (classifiers, templates, YOLO).
* ``valid`` is only for choosing methods / parameters / thresholds.
* ``test`` labels are only for scoring; predictors receive pixels only.

Run ``uv run objrec-check-data`` to verify the dataset is in place.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import yaml

from objrec.config import (
    DATA_DIR,
    DATASET_FOLDERS,
    EXPECTED_COUNTS,
    IMAGE_EXTS,
    PROBLEMS,
    SPLITS,
    Problem,
    Split,
)


@dataclass(frozen=True)
class Sample:
    """One annotated image. ``bbox`` is YOLO-normalised (cx, cy, w, h)."""

    path: Path
    label: str
    class_id: int
    bbox: tuple[float, float, float, float] | None

    def load(self) -> np.ndarray:
        return imread(self.path)


def imread(path: str | Path) -> np.ndarray:
    """``cv2.imread`` that also works with non-ASCII paths on Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return img


def problem_dir(problem: Problem) -> Path:
    """Locate the problem folder, allowing for an extra top-level folder from unzipping."""
    name = DATASET_FOLDERS[problem]
    candidates = [DATA_DIR / name, *DATA_DIR.glob(f"*/{name}")]
    for c in candidates:
        if (c / "data.yaml").is_file():
            return c
    raise FileNotFoundError(
        f"Could not find '{name}/data.yaml' under {DATA_DIR}. "
        "Extract IF4073-Tugas4-Dataset.zip into data/ (see README)."
    )


def data_yaml(problem: Problem) -> Path:
    return problem_dir(problem) / "data.yaml"


@lru_cache(maxsize=None)
def class_names(problem: Problem) -> list[str]:
    with open(data_yaml(problem), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    names = cfg["names"]
    if isinstance(names, dict):  # {0: 'paper', 1: 'rock', ...}
        names = [names[k] for k in sorted(names)]
    return [str(n) for n in names]


def _split_dirs(problem: Problem, split: Split) -> tuple[Path, Path]:
    root = problem_dir(problem)
    for img_dir, lbl_dir in (
        (root / split / "images", root / split / "labels"),
        (root / "images" / split, root / "labels" / split),
    ):
        if img_dir.is_dir():
            return img_dir, lbl_dir
    raise FileNotFoundError(f"No images folder for split '{split}' in {root}")


def _read_label(lbl_path: Path) -> tuple[int, tuple[float, float, float, float]] | None:
    """Read the first box of a YOLO label file (each image has exactly one object)."""
    if not lbl_path.is_file():
        return None
    for line in lbl_path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 5:
            cid = int(parts[0])
            cx, cy, w, h = map(float, parts[1:5])
            return cid, (cx, cy, w, h)
    return None


@lru_cache(maxsize=None)
def load_split(problem: Problem, split: Split) -> tuple[Sample, ...]:
    """Return all samples of a split, sorted by filename for reproducibility."""
    names = class_names(problem)
    img_dir, lbl_dir = _split_dirs(problem, split)
    samples: list[Sample] = []
    for img_path in sorted(img_dir.iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        ann = _read_label(lbl_dir / f"{img_path.stem}.txt")
        if ann is None:
            raise ValueError(f"Missing/empty label for {img_path.name}")
        cid, bbox = ann
        samples.append(Sample(img_path, names[cid], cid, bbox))
    return tuple(samples)


def load_xy(problem: Problem, split: Split) -> tuple[list[np.ndarray], list[str]]:
    """Load all images of a split into memory together with their labels."""
    samples = load_split(problem, split)
    return [s.load() for s in samples], [s.label for s in samples]


def bbox_to_xyxy(bbox: tuple[float, float, float, float], width: int, height: int) -> tuple[int, int, int, int]:
    """Convert a normalised YOLO box to absolute pixel corners (x1, y1, x2, y2)."""
    cx, cy, w, h = bbox
    x1 = int(round((cx - w / 2) * width))
    y1 = int(round((cy - h / 2) * height))
    x2 = int(round((cx + w / 2) * width))
    y2 = int(round((cy + h / 2) * height))
    return max(0, x1), max(0, y1), min(width, x2), min(height, y2)


def main() -> None:
    """Print a summary of the dataset and check split sizes against the spec."""
    print(f"Data dir: {DATA_DIR}")
    ok = True
    for problem in PROBLEMS:
        try:
            names = class_names(problem)
        except FileNotFoundError as e:
            print(f"[{problem}] MISSING: {e}")
            ok = False
            continue
        print(f"\n[{problem}] {problem_dir(problem)}")
        print(f"  {len(names)} classes: {names if len(names) <= 10 else names[:10] + ['...']}")
        for split in SPLITS:
            samples = load_split(problem, split)
            expected = EXPECTED_COUNTS[problem][split]
            per_class = Counter(s.label for s in samples)
            status = "OK" if len(samples) == expected else f"EXPECTED {expected}"
            ok &= len(samples) == expected
            print(
                f"  {split:<5}: {len(samples):>5} images [{status}], "
                f"per-class min/max = {min(per_class.values())}/{max(per_class.values())}"
            )
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
