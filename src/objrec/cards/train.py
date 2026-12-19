"""Train the classical playing-card recognizer (Part C).

Rules enforced:
- Templates (52 full-card templates + 52 corner templates) and the red/black
  suit color threshold are learned ONLY from the ``train`` split.
- Fusion weights (corner NCC vs full-card NCC vs suit color cue) are selected
  ONLY on the ``valid`` split.
- ``test`` is never touched here.

Run with:
    uv run objrec-train-cards
"""

from __future__ import annotations

import time
from collections import defaultdict

import cv2
import joblib
import numpy as np
from sklearn.svm import LinearSVC

from objrec.cards import features as F
from objrec.cards.classical import MODEL_PATH, CardsClassical
from objrec.config import MODELS_DIR
from objrec.data import bbox_to_xyxy, class_names, load_split


def _quad_matches_gt(quad: np.ndarray, bbox: tuple[float, float, float, float], W: int, H: int) -> bool:
    x1, y1, x2, y2 = bbox_to_xyxy(bbox, W, H)
    qx1, qy1 = quad.min(axis=0)
    qx2, qy2 = quad.max(axis=0)
    ix1, iy1 = max(x1, qx1), max(y1, qy1)
    ix2, iy2 = min(x2, qx2), min(y2, qy2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (x2 - x1) * (y2 - y1) + (qx2 - qx1) * (qy2 - qy1) - inter
    return (inter / max(union, 1.0)) >= 0.65


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - a.mean()
    b0 = b - b.mean()
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    return float((a0 * b0).sum() / denom) if denom > 1e-8 else 0.0


def build_templates() -> dict:
    """Build 52-class canonical templates strictly from the train split."""
    samples = load_split("cards", "train")
    classes = class_names("cards")
    by_class: dict[str, list[tuple[np.ndarray, np.ndarray, float]]] = defaultdict(list)

    t0 = time.perf_counter()
    detected = 0
    for idx, s in enumerate(samples):
        img = s.load()
        H, W = img.shape[:2]
        quad, _ = F.detect_card_quad(img)
        if quad is None or not _quad_matches_gt(quad, s.bbox, W, H):
            continue
        detected += 1
        warped = F.warp_card(img, quad)
        ng = F.normalize_gray(warped)
        full = F.extract_full_template(ng)
        red = F.ink_redness(warped)
        by_class[s.label].append((ng, full, red))
        if (idx + 1) % 500 == 0 or idx + 1 == len(samples):
            print(f"  [train] processed {idx + 1}/{len(samples)} (good warps: {detected})")

    full_templates = []
    corner_templates = []
    red_vals: list[float] = []
    black_vals: list[float] = []
    hog_X: list[np.ndarray] = []
    hog_y: list[int] = []

    for c_idx, c in enumerate(classes):
        items = by_class[c]
        if not items:
            raise RuntimeError(f"No valid training warps for class {c}!")

        # Align all warps of class c to the orientation (0° vs 180°) of the first sample.
        ref_full = items[0][1]
        aligned_fulls = []
        aligned_corners = []
        for ng, full, red in items:
            full180 = full[::-1, ::-1]
            if _ncc(full180, ref_full) > _ncc(full, ref_full):
                ng_use = np.ascontiguousarray(ng[::-1, ::-1])
                full_use = full180
            else:
                ng_use = ng
                full_use = full
            aligned_fulls.append(full_use)
            # Both TL and BR-180 corners carry the identical upright rank+suit!
            aligned_corners.append(F.extract_corner_template(ng_use))
            aligned_corners.append(F.extract_corner_template(np.ascontiguousarray(ng_use[::-1, ::-1])))
            # Add both 0° and 180° HOG features (train split only) so SVM is 180°-invariant
            hog_X.append(F.hog_feature(full_use))
            hog_y.append(c_idx)
            hog_X.append(F.hog_feature(np.ascontiguousarray(full_use[::-1, ::-1])))
            hog_y.append(c_idx)
            if F.is_red_label(c):
                red_vals.append(red)
            else:
                black_vals.append(red)

        full_tpl = np.mean(aligned_fulls, axis=0).astype(np.float32)
        corner_tpl = np.mean(aligned_corners, axis=0).astype(np.float32)
        full_templates.append(full_tpl)
        corner_templates.append(corner_tpl)

    print(f"[train] Fitting LinearSVC on {len(hog_X)} HOG descriptors...")
    hog_svm = LinearSVC(C=1.0, dual="auto", random_state=42)
    hog_svm.fit(np.stack(hog_X, axis=0), np.array(hog_y, dtype=np.int32))

    # Optimal 1D midpoint threshold between red and black ink redness (from train only)
    red_med = float(np.median(red_vals))
    black_med = float(np.median(black_vals))
    red_thresh = 0.5 * (red_med + black_med)
    print(
        f"[train] Built 52 templates + HOG LinearSVC in {time.perf_counter() - t0:.1f}s | "
        f"good warps: {detected}/{len(samples)} ({100 * detected / len(samples):.1f}%) | "
        f"red_med={red_med:.3f}, black_med={black_med:.3f}, thresh={red_thresh:.3f}"
    )

    return {
        "classes": classes,
        "full_templates": np.stack(full_templates, axis=0),  # (52, 96, 64)
        "corner_templates": np.stack(corner_templates, axis=0),  # (52, 90, 40)
        "hog_coef": hog_svm.coef_.astype(np.float32),  # (52, D)
        "hog_intercept": hog_svm.intercept_.astype(np.float32),  # (52,)
        "is_red": np.array([F.is_red_label(c) for c in classes], dtype=bool),
        "red_thresh": red_thresh,
        "w_corner": 0.7,
        "w_full": 1.0,
        "w_hog": 0.5,
        "w_color": 0.2,
    }


def tune_on_valid(model: dict) -> dict:
    """Tune fusion weights strictly on the valid split."""
    samples = load_split("cards", "valid")
    classes = model["classes"]
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    rec = CardsClassical(model)

    print(f"[valid] Extracting raw scores on {len(samples)} validation images...")
    t0 = time.perf_counter()
    cached = []
    missed = 0
    for s in samples:
        out = rec.run(s.load(), with_steps=False)
        if out["label"] is None:
            missed += 1
            cached.append((cls_to_idx[s.label], None, None, None, None))
        else:
            cached.append(
                (cls_to_idx[s.label], out["corner_scores"], out["full_scores"], out["hog_scores"], out["color_bonus"])
            )
    print(f"[valid] Done in {time.perf_counter() - t0:.1f}s (missed detections: {missed}/{len(samples)})")

    best_acc = -1.0
    best_weights = (0.7, 1.0, 0.5, 0.2)

    for w_c in (0.3, 0.6, 0.9, 1.2):
        for w_f in (0.3, 0.7, 1.1, 1.5):
            for w_h in (0.2, 0.4, 0.7, 1.0, 1.4):
                for w_col in (0.1, 0.2, 0.4, 0.6):
                    correct = 0
                    for gt_idx, cs, fs, hs, col in cached:
                        if cs is None:
                            continue
                        fused = w_c * cs + w_f * fs + w_h * hs + w_col * col
                        if int(np.argmax(fused)) == gt_idx:
                            correct += 1
                    acc = correct / len(cached)
                    if acc > best_acc:
                        best_acc = acc
                        best_weights = (w_c, w_f, w_h, w_col)

    model["w_corner"], model["w_full"], model["w_hog"], model["w_color"] = best_weights
    print(
        f"[valid] Best fusion weights: w_corner={best_weights[0]}, w_full={best_weights[1]}, "
        f"w_hog={best_weights[2]}, w_color={best_weights[3]} -> valid accuracy = {100 * best_acc:.2f}% "
        f"({int(round(best_acc * len(samples)))}/{len(samples)})"
    )
    return model


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model = build_templates()
    model = tune_on_valid(model)
    joblib.dump(model, MODEL_PATH, compress=3)
    print(f"Saved classical cards model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
