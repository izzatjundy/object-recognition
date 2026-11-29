"""Project-wide paths and constants.

Every path is resolved relative to the repository root so scripts work no
matter which directory they are launched from. The dataset location can be
overridden with the ``OBJREC_DATA_DIR`` environment variable (handy on Colab /
Kaggle where the dataset lives somewhere else).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.environ.get("OBJREC_DATA_DIR", ROOT / "data")).resolve()
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

Problem = Literal["rps", "cards"]
Method = Literal["classical", "yolo"]
Split = Literal["train", "valid", "test"]

PROBLEMS: tuple[Problem, ...] = ("rps", "cards")
METHODS: tuple[Method, ...] = ("classical", "yolo")
SPLITS: tuple[Split, ...] = ("train", "valid", "test")

# Folder name of each problem inside the official dataset archive.
DATASET_FOLDERS: dict[Problem, str] = {
    "rps": "rock-paper-scissors",
    "cards": "playing-cards",
}

# Expected split sizes from the assignment spec, used as a sanity check.
EXPECTED_COUNTS: dict[Problem, dict[Split, int]] = {
    "rps": {"train": 483, "valid": 138, "test": 69},
    "cards": {"train": 3640, "valid": 1040, "test": 520},
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
