"""Unit tests for Part C classical playing-card features and recognizer."""

from __future__ import annotations

import numpy as np

from objrec.cards import features as F
from objrec.cards.classical import MODEL_PATH, CardsClassical
from objrec.interface import get_recognizer


def test_order_quad_portrait():
    # Landscape rectangle 300x200 -> top edge should become the shorter side (200)
    quad = np.array([[10, 20], [310, 20], [310, 220], [10, 220]], dtype=np.float32)
    ordered = F.order_quad_portrait(quad)
    top_len = float(np.linalg.norm(ordered[1] - ordered[0]))
    side_len = float(np.linalg.norm(ordered[2] - ordered[1]))
    assert top_len < side_len


def test_cards_classical_interface_on_synthetic_blank():
    if not MODEL_PATH.is_file():
        return
    rec = get_recognizer("cards", "classical")
    assert isinstance(rec, CardsClassical)
    blank = np.zeros((300, 300, 3), dtype=np.uint8)
    out = rec.predict(blank, with_steps=True)
    assert out["label"] is None
    assert out["conf"] == 0.0
    assert out["time_ms"] >= 0.0
    assert len(out["steps"]) >= 2
