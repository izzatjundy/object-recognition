"""YOLO inference wrapper implementing the shared ``Recognizer`` interface.

Artifacts per problem (produced by training + threshold selection):

    models/yolo_<problem>.pt     fine-tuned weights
    models/yolo_<problem>.json   {"conf": float, "iou": float, "imgsz": int}

The thresholds in the JSON are chosen on the *valid* split only. Following the
assignment, the predicted class is the highest-confidence box after the
confidence threshold; no box means a missed detection (label=None).
"""

from __future__ import annotations

import json

import numpy as np

from objrec.config import MODELS_DIR, Problem
from objrec.interface import Recognizer

DEFAULT_PARAMS = {"conf": 0.25, "iou": 0.7, "imgsz": 640}


def weights_path(problem: Problem):
    return MODELS_DIR / f"yolo_{problem}.pt"


def params_path(problem: Problem):
    return MODELS_DIR / f"yolo_{problem}.json"


def load_params(problem: Problem) -> dict:
    params = dict(DEFAULT_PARAMS)
    p = params_path(problem)
    if p.is_file():
        params.update(json.loads(p.read_text()))
    return params


class YoloRecognizer(Recognizer):
    method = "yolo"

    def __init__(self, problem: Problem) -> None:
        super().__init__()
        self.problem = problem
        self.model = None
        self.params = load_params(problem)

    def load(self) -> None:
        from ultralytics import YOLO

        w = weights_path(self.problem)
        if not w.is_file():
            raise FileNotFoundError(f"YOLO weights not found: {w} (see README for download link)")
        self.model = YOLO(str(w))
        # Warm-up so the first timed prediction doesn't include CUDA/graph init.
        self.model.predict(np.zeros((64, 64, 3), np.uint8), imgsz=self.params["imgsz"], verbose=False)

    def _predict(self, img_bgr: np.ndarray, with_steps: bool) -> tuple[str | None, float, dict[str, np.ndarray]]:
        res = self.model.predict(
            img_bgr,
            conf=self.params["conf"],
            iou=self.params["iou"],
            imgsz=self.params["imgsz"],
            verbose=False,
        )[0]
        steps: dict[str, np.ndarray] = {}
        if with_steps:
            steps["detections"] = res.plot()  # BGR image with boxes, labels, confidences
        if res.boxes is None or len(res.boxes) == 0:
            return None, 0.0, steps
        best = int(res.boxes.conf.argmax())
        cls_id = int(res.boxes.cls[best])
        return res.names[cls_id], float(res.boxes.conf[best]), steps
