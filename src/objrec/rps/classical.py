"""Part B: classical rock-paper-scissors recognition (no deep learning).

Steps for one image:
1. Resize so the longest side is 320 px.
2. Skin segmentation: per-pixel P(skin | Cr, Cb) from a Bayesian histogram
   learned on the train hand boxes, thresholded and cleaned with morphology.
3. Candidate windows: square sliding windows over an image pyramid, kept only
   if at least 25% of the window is skin.
4. Linear SVM on HOG + skin-grid features scores every candidate; the best 15
   (after NMS) go on.
5. RBF SVM "hand selector" (appearance + position prior) picks the hand window.
6. The hand crop is described with HOG and classified by an RBF SVM; its
   scores are fused with a whole-image HOG + RBF SVM classifier. The fusion
   weight was chosen on the valid split.

Models come from ``models/rps_classical.joblib`` (``uv run objrec-train-rps``).
"""

from __future__ import annotations

import cv2
import joblib
import numpy as np

from objrec.config import MODELS_DIR
from objrec.interface import Recognizer
from objrec.rps import features as F

MODEL_PATH = MODELS_DIR / "rps_classical.joblib"


def _zscore(d: np.ndarray) -> np.ndarray:
    return (d - d.mean()) / (d.std() + 1e-6)


class RPSClassical(Recognizer):
    problem = "rps"
    method = "classical"

    def __init__(self, model: dict | None = None) -> None:
        super().__init__()
        self.m = model
        if model is not None:
            self._loaded = True

    def load(self) -> None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"{MODEL_PATH} not found; run `uv run objrec-train-rps`")
        self.m = joblib.load(MODEL_PATH)

    # ------------------------------------------------------------------ core
    def run(self, img_bgr: np.ndarray, with_steps: bool) -> dict:
        """Full pipeline; returns the label plus internals used by training and the GUI."""
        m = self.m
        img, _ = F.resize_max(img_bgr)
        H, W = img.shape[:2]
        prob = F.skin_prob(img, m["skin_lut"])
        mask = F.skin_mask(prob)

        feats, boxes = F.candidates(img, prob, mask)
        box, top = None, np.array([], int)
        crop_scores = np.zeros(len(m["classes"]), np.float32)
        if len(boxes):
            lin = feats @ m["linear"]["coef"] + m["linear"]["intercept"]
            top = F.nms(boxes, lin, F.TOPK)
            ctx = np.array([F.context(boxes[j], W, H, lin[j]) for j in top], np.float32)
            sel = m["selector_svm"].decision_function(np.hstack([m["selector_app"].transform(feats[top]), ctx]))
            box = tuple(boxes[top[int(np.argmax(sel))]])
            crop = F.warp_square(img, box, F.CROP_SIZE)
            crop_scores = m["crop_clf"].decision_function(F.crop_feature(crop)[None])[0]
        whole_scores = m["whole_clf"].decision_function(F.whole_feature(img)[None])[0]

        a = m["alpha"] if box is not None else 0.0  # no skin window -> whole-image classifier only
        fused = a * _zscore(crop_scores) + (1 - a) * _zscore(whole_scores)
        p = np.exp(fused - fused.max())
        p /= p.sum()
        k = int(np.argmax(fused))
        out = {
            "label": m["classes"][k],
            "conf": float(p[k]),
            "box": box,
            "crop_scores": crop_scores,
            "whole_scores": whole_scores,
            "steps": {},
        }
        if with_steps:
            out["steps"] = self._steps(img, prob, mask, boxes, top, box, out["label"], out["conf"])
        return out

    def _predict(self, img_bgr: np.ndarray, with_steps: bool) -> tuple[str | None, float, dict[str, np.ndarray]]:
        out = self.run(img_bgr, with_steps)
        return out["label"], out["conf"], out["steps"]

    # ------------------------------------------------------------------ visualisation
    @staticmethod
    def _steps(img, prob, mask, boxes, top, box, label, conf) -> dict[str, np.ndarray]:
        def rect(im, b, color, t=2):
            x1, y1, x2, y2 = (int(round(v)) for v in b)
            cv2.rectangle(im, (x1, y1), (x2, y2), color, t)

        steps = {"1. input (resized)": img.copy()}
        steps["2. skin probability"] = cv2.applyColorMap((prob * 255).astype(np.uint8), cv2.COLORMAP_JET)
        steps["3. skin mask (morphology)"] = (mask * 255).astype(np.uint8)
        cand = img.copy()
        for j in top:
            rect(cand, boxes[j], (0, 255, 255), 1)
        if box is not None:
            rect(cand, box, (0, 0, 255), 2)
        steps["4. candidate windows (yellow) / selected hand (red)"] = cand
        if box is not None:
            crop = F.warp_square(img, box, F.CROP_SIZE)
            steps["5. hand crop"] = crop
            steps["6. HOG of hand crop"] = F.hog_visual(crop)
        res = img.copy()
        if box is not None:
            rect(res, box, (0, 200, 0), 2)
        cv2.putText(res, f"{label} ({conf:.2f})", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
        cv2.putText(res, f"{label} ({conf:.2f})", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1)
        steps["7. result"] = res
        return steps
