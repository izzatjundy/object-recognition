"""Part C: classical playing-card recognition (Person B).

Suggested pipeline: card contour detection -> perspective warp -> corner
crop (rank + suit) -> template matching against templates built from the
train split only -> one of 52 labels (e.g. "AH", "10C", "KS").
"""

from __future__ import annotations

import numpy as np

from objrec.interface import Recognizer


class CardsClassical(Recognizer):
    problem = "cards"
    method = "classical"

    def _predict(self, img_bgr: np.ndarray, with_steps: bool) -> tuple[str | None, float, dict[str, np.ndarray]]:
        raise NotImplementedError("Cards classical pipeline not implemented yet")
