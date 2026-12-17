"""Part C: classical playing-card recognition (52 classes, no deep learning).

Pipeline for one image:
1. Multi-cue segmentation (smooth low-saturation regions + brightness + Canny edges)
   and convex-hull 4-line intersection to detect the card quadrilateral.
2. Perspective warp into a canonical portrait frame (200 x 300).
3. Illumination-normalized grayscale conversion.
4. Translation-tolerant Normalized Cross-Correlation (NCC) template matching on
   both top-left and 180-deg rotated bottom-right corners against 52 templates
   learned strictly from the train split.
5. Full-card NCC template matching (0° and 180°) against 52 full-card templates.
6. Ink redness cue to separate red suits (H, D) from black suits (C, S).
7. Weighted fusion (weights tuned strictly on valid split) -> final class label.

Model artifact: ``models/cards_classical.joblib`` (``uv run objrec-train-cards``).
"""

from __future__ import annotations

import cv2
import joblib
import numpy as np

from objrec.cards import features as F
from objrec.config import MODELS_DIR
from objrec.interface import Recognizer

MODEL_PATH = MODELS_DIR / "cards_classical.joblib"


class CardsClassical(Recognizer):
    problem = "cards"
    method = "classical"

    def __init__(self, model: dict | None = None) -> None:
        super().__init__()
        self.m = model
        self._full_zero: np.ndarray | None = None
        self._full_norm: np.ndarray | None = None
        if model is not None:
            self._prepare_cache()
            self._loaded = True

    def _prepare_cache(self) -> None:
        ft = self.m["full_templates"].reshape(len(self.m["classes"]), -1).astype(np.float32)
        ft_z = ft - ft.mean(axis=1, keepdims=True)
        ft_n = np.linalg.norm(ft_z, axis=1) + 1e-8
        self._full_zero = ft_z
        self._full_norm = ft_n

    def load(self) -> None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"{MODEL_PATH} not found; run `uv run objrec-train-cards`")
        self.m = joblib.load(MODEL_PATH)
        self._prepare_cache()

    def _full_ncc_all(self, full_img: np.ndarray) -> np.ndarray:
        """Vectorized NCC between one (96x64) card and all 52 full-card templates (0° & 180°)."""
        scores = []
        for variant in (full_img, full_img[::-1, ::-1]):
            v = variant.reshape(-1).astype(np.float32)
            v = v - v.mean()
            vn = float(np.linalg.norm(v)) + 1e-8
            scores.append((self._full_zero @ v) / (self._full_norm * vn))
        return np.maximum(scores[0], scores[1])

    def _corner_ncc_all(self, tl_search: np.ndarray, br_search: np.ndarray) -> np.ndarray:
        """Translation-tolerant NCC against all 52 corner templates across TL & BR-180."""
        tpls = self.m["corner_templates"]
        n = len(tpls)
        out = np.empty(n, dtype=np.float32)
        for i in range(n):
            tpl = tpls[i]
            s_tl = float(cv2.matchTemplate(tl_search, tpl, cv2.TM_CCOEFF_NORMED).max())
            s_br = float(cv2.matchTemplate(br_search, tpl, cv2.TM_CCOEFF_NORMED).max())
            # Use max + slight average so one clean corner still rescues a slightly clipped corner
            out[i] = 0.65 * max(s_tl, s_br) + 0.35 * 0.5 * (s_tl + s_br)
        return out

    def run(self, img_bgr: np.ndarray, with_steps: bool) -> dict:
        m = self.m
        quad, mask_vis = F.detect_card_quad(img_bgr)
        if quad is None:
            steps = {}
            if with_steps:
                steps["1. input"] = img_bgr.copy()
                steps["2. segmentation mask"] = mask_vis
                res = img_bgr.copy()
                cv2.putText(res, "No card detected", (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                steps["3. result"] = res
            return {
                "label": None,
                "conf": 0.0,
                "quad": None,
                "corner_scores": None,
                "full_scores": None,
                "hog_scores": None,
                "color_bonus": None,
                "steps": steps,
            }

        warped = F.warp_card(img_bgr, quad)
        ng = F.normalize_gray(warped)
        tl_search, br_search = F.extract_corner_patches(ng)
        full_img = F.extract_full_template(ng)

        corner_scores = self._corner_ncc_all(tl_search, br_search)
        full_scores = self._full_ncc_all(full_img)

        hog_vec = F.hog_feature(full_img)
        raw_hog = m["hog_coef"] @ hog_vec + m["hog_intercept"]
        # Scale HOG SVM decision scores to comparable range with NCC [-1, 1]
        hog_scores = (raw_hog - raw_hog.mean()) / (raw_hog.std() + 1e-6) * 0.25

        red_val = F.ink_redness(warped)
        is_red_card = red_val >= m["red_thresh"]
        color_bonus = np.where(m["is_red"] == is_red_card, 1.0, -1.0).astype(np.float32)

        fused = (
            m["w_corner"] * corner_scores
            + m["w_full"] * full_scores
            + m["w_hog"] * hog_scores
            + m["w_color"] * color_bonus
        )
        best_idx = int(np.argmax(fused))
        label = m["classes"][best_idx]

        # Calibrated confidence from softmax over top scores (temperature=0.15)
        shifted = (fused - fused.max()) / 0.15
        probs = np.exp(shifted)
        probs /= probs.sum()
        conf = float(probs[best_idx])

        steps = {}
        if with_steps:
            steps = self._steps(img_bgr, mask_vis, quad, warped, full_img, tl_search, br_search, best_idx, label, conf)

        return {
            "label": label,
            "conf": conf,
            "quad": quad,
            "corner_scores": corner_scores,
            "full_scores": full_scores,
            "hog_scores": hog_scores,
            "color_bonus": color_bonus,
            "steps": steps,
        }

    def _predict(self, img_bgr: np.ndarray, with_steps: bool) -> tuple[str | None, float, dict[str, np.ndarray]]:
        out = self.run(img_bgr, with_steps)
        return out["label"], out["conf"], out["steps"]

    def _steps(
        self,
        img_bgr: np.ndarray,
        mask_vis: np.ndarray,
        quad: np.ndarray,
        warped: np.ndarray,
        full_img: np.ndarray,
        tl_search: np.ndarray,
        br_search: np.ndarray,
        best_idx: int,
        label: str,
        conf: float,
    ) -> dict[str, np.ndarray]:
        steps: dict[str, np.ndarray] = {"1. input": img_bgr.copy()}
        steps["2. segmentation mask"] = mask_vis

        quad_vis = img_bgr.copy()
        pts = F.order_quad_portrait(quad).astype(np.int32)
        cv2.polylines(quad_vis, [pts], True, (0, 255, 0), 3)
        for p in pts:
            cv2.circle(quad_vis, tuple(p), 6, (0, 0, 255), -1)
        steps["3. detected card quad"] = quad_vis

        steps["4. perspective warp (200x300)"] = warped.copy()
        steps["5. HOG features"] = F.hog_visual(full_img)

        # Show extracted corners (TL + BR-180) alongside best matched corner template
        tl_u8 = (np.clip(tl_search, 0, 1) * 255).astype(np.uint8)
        br_u8 = (np.clip(br_search, 0, 1) * 255).astype(np.uint8)
        tpl_u8 = (np.clip(self.m["corner_templates"][best_idx], 0, 1) * 255).astype(np.uint8)
        tpl_pad = cv2.resize(tpl_u8, (tl_u8.shape[1], tl_u8.shape[0]), interpolation=cv2.INTER_NEAREST)
        sep = np.full((tl_u8.shape[0], 6), 128, dtype=np.uint8)
        corner_panel = np.hstack([tl_u8, sep, br_u8, sep, tpl_pad])
        steps["6. corners (TL | BR-180 | template)"] = cv2.cvtColor(corner_panel, cv2.COLOR_GRAY2BGR)

        res = img_bgr.copy()
        cv2.polylines(res, [pts], True, (0, 220, 0), 3)
        x, y = int(pts[:, 0].min()), max(28, int(pts[:, 1].min()) - 10)
        text = f"{label} ({conf:.2f})"
        cv2.putText(res, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4)
        cv2.putText(res, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        steps["7. result"] = res
        return steps
