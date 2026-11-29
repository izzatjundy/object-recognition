"""Shared predictor interface (day-1 agreement between Person A and Person B).

Every method (RPS classical, cards classical, RPS YOLO, cards YOLO) is a
``Recognizer`` subclass exposing::

    predict(img_bgr) -> {"label": str | None, "conf": float,
                         "steps": {name: image}, "time_ms": float}

* ``label`` is ``None`` for a missed detection; evaluation counts it as wrong.
* ``steps`` maps a display name to an intermediate image (BGR or grayscale
  uint8) for the GUI, e.g. ``{"mask": ..., "hog": ..., "result": ...}``.
* ``time_ms`` covers preprocessing + inference only. Model loading happens in
  ``__init__`` / ``load()`` and is excluded.

Subclasses implement ``_predict`` and never measure time themselves.
Use ``get_recognizer(problem, method)`` to obtain a ready instance.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import TypedDict

import numpy as np

from objrec.config import Method, Problem


class Prediction(TypedDict):
    label: str | None
    conf: float
    steps: dict[str, np.ndarray]
    time_ms: float


class Recognizer(ABC):
    problem: Problem
    method: Method

    def __init__(self) -> None:
        self._loaded = False

    def load(self) -> None:
        """Load weights / classifiers / templates. Called once, before timing."""

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()
            self._loaded = True

    @abstractmethod
    def _predict(self, img_bgr: np.ndarray, with_steps: bool) -> tuple[str | None, float, dict[str, np.ndarray]]:
        """Return ``(label, conf, steps)``. Skip building step images when ``with_steps`` is False."""

    def predict(self, img_bgr: np.ndarray, with_steps: bool = True) -> Prediction:
        """Run recognition on one BGR image.

        ``with_steps=False`` lets the evaluation harness skip visualisations
        that are not part of the method itself.
        """
        if img_bgr is None or img_bgr.ndim != 3:
            raise ValueError("predict() expects a BGR image of shape (H, W, 3)")
        self._ensure_loaded()
        t0 = time.perf_counter()
        label, conf, steps = self._predict(img_bgr, with_steps)
        elapsed = (time.perf_counter() - t0) * 1000.0
        return {"label": label, "conf": float(conf), "steps": steps, "time_ms": elapsed}


def get_recognizer(problem: Problem, method: Method) -> Recognizer:
    """Factory used by the GUI and the evaluation harness. Imports lazily so a
    missing heavy dependency only affects the method that needs it."""
    if problem == "rps" and method == "classical":
        from objrec.rps.classical import RPSClassical

        return RPSClassical()
    if problem == "cards" and method == "classical":
        from objrec.cards.classical import CardsClassical

        return CardsClassical()
    if method == "yolo":
        from objrec.yolo.recognizer import YoloRecognizer

        return YoloRecognizer(problem)
    raise ValueError(f"Unknown combination: problem={problem!r}, method={method!r}")
