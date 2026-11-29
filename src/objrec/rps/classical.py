"""Part B: classical rock-paper-scissors recognition (Person A).

Planned pipeline: skin/background segmentation -> morphology -> crop hand ->
HOG (+ shape features) -> SVM. Classifier is fitted on the train split only
and saved to ``models/rps_classical.joblib``.
"""

from __future__ import annotations

import numpy as np

from objrec.interface import Recognizer


class RPSClassical(Recognizer):
    problem = "rps"
    method = "classical"

    def _predict(self, img_bgr: np.ndarray, with_steps: bool) -> tuple[str | None, float, dict[str, np.ndarray]]:
        raise NotImplementedError("RPS classical pipeline not implemented yet")
