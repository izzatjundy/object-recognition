import numpy as np
import pytest

from objrec.data import bbox_to_xyxy
from objrec.interface import Recognizer


class Dummy(Recognizer):
    problem = "rps"
    method = "classical"

    def load(self):
        self.loaded_count = getattr(self, "loaded_count", 0) + 1

    def _predict(self, img_bgr, with_steps):
        steps = {"gray": img_bgr[..., 0]} if with_steps else {}
        return "rock", 0.9, steps


def test_predict_contract():
    r = Dummy()
    img = np.zeros((32, 32, 3), np.uint8)
    out = r.predict(img)
    assert set(out) == {"label", "conf", "steps", "time_ms"}
    assert out["label"] == "rock" and isinstance(out["conf"], float)
    assert out["time_ms"] >= 0 and "gray" in out["steps"]
    assert r.predict(img, with_steps=False)["steps"] == {}
    assert r.loaded_count == 1  # load() runs once, outside timing


def test_predict_rejects_gray():
    with pytest.raises(ValueError):
        Dummy().predict(np.zeros((32, 32), np.uint8))


def test_bbox_to_xyxy():
    assert bbox_to_xyxy((0.5, 0.5, 0.5, 0.5), 100, 200) == (25, 50, 75, 150)
