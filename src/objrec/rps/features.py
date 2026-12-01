"""Building blocks of the classical rock-paper-scissors pipeline (Part B).

Pipeline (see ``classical.py``)::

    resize -> skin probability (Bayesian CrCb histogram) -> threshold + morphology
    -> skin-filtered sliding windows -> linear SVM on HOG + skin grid (top-K, NMS)
    -> RBF SVM hand selector (+ position prior) -> hand crop -> HOG -> RBF SVM (3 classes)
    late-fused with a whole-image HOG -> RBF SVM classifier.

All models are fitted on the train split only (see ``train.py``).
"""

from __future__ import annotations

import random

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from skimage.feature import hog

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in resized-image pixels

# ---- geometry / sliding window ----
MAXSIDE = 320  # images are resized so that max(h, w) == MAXSIDE
WIN = 64  # detector window (pixels, square)
CELL = 8  # HOG cell size
NC = WIN // CELL  # cells per window side
BPW = NC - 1  # 2x2-cell blocks per window side
SCALES = [1.5 / 1.2**i for i in range(10)]  # pyramid: hand sides ~43..220 px
TAU = 0.25  # min skin fraction for a candidate window
TOPK = 15  # candidates kept after the linear stage

# ---- skin model ----
SKIN_BINS = 32
SKIN_T = 0.5

# ---- classifiers ----
CROP_SIZE = 128  # crop resolution before resizing to 64x64 for HOG
WHOLE_SIZE = (160, 120)


def resize_max(img: np.ndarray, maxside: int = MAXSIDE) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    f = maxside / max(h, w)
    return cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA), f


def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# ---------------------------------------------------------------- skin model
def _crcb_bins(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    return (ycc[..., 1].astype(np.int32) * SKIN_BINS // 256), (ycc[..., 2].astype(np.int32) * SKIN_BINS // 256)


def fit_skin_lut(images: list[np.ndarray], boxes: list[Box]) -> np.ndarray:
    """P(skin | Cr, Cb) with equal priors. 'Skin' pixels = inner 2/3 of each train hand box."""
    hs = np.ones((SKIN_BINS, SKIN_BINS))
    hn = np.ones((SKIN_BINS, SKIN_BINS))
    for img, (x1, y1, x2, y2) in zip(images, boxes):
        cr, cb = _crcb_bins(img)
        m = np.zeros(cr.shape, bool)
        dx, dy = int((x2 - x1) / 6), int((y2 - y1) / 6)
        m[int(y1) + dy : int(y2) - dy, int(x1) + dx : int(x2) - dx] = True
        np.add.at(hs, (cr[m], cb[m]), 1)
        np.add.at(hn, (cr[~m], cb[~m]), 1)
    ps, pn = hs / hs.sum(), hn / hn.sum()
    return (ps / (ps + pn)).astype(np.float32)


def skin_prob(img: np.ndarray, lut: np.ndarray) -> np.ndarray:
    cr, cb = _crcb_bins(img)
    return lut[cr, cb]


def skin_mask(prob: np.ndarray) -> np.ndarray:
    """Threshold + opening (remove speckles) + closing (fill small holes). Returns float32 {0,1}."""
    m = (prob >= SKIN_T).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return m.astype(np.float32)


# ---------------------------------------------------------------- window features
def hog_blocks(gray: np.ndarray) -> np.ndarray:
    return hog(
        gray, orientations=9, pixels_per_cell=(CELL, CELL), cells_per_block=(2, 2),
        block_norm="L2-Hys", feature_vector=False,
    ).astype(np.float32)


def _cell_means(p: np.ndarray) -> np.ndarray:
    nr, nc = p.shape[0] // CELL, p.shape[1] // CELL
    return p[: nr * CELL, : nc * CELL].reshape(nr, CELL, nc, CELL).mean((1, 3))


def level_features(img: np.ndarray, prob: np.ndarray) -> np.ndarray:
    """Features of every 64x64 window (stride = 1 cell) of one pyramid level -> (ny, nx, D).

    HOG is computed once for the whole level and sliced per window, which is
    equivalent (up to border gradients) to computing it on each window.
    D = 7*7*2*2*9 HOG + 8*8 skin-probability grid = 1828.
    """
    b = hog_blocks(to_gray(img))
    v = sliding_window_view(b, (BPW, BPW), axis=(0, 1))  # (ny, nx, 2, 2, 9, BPW, BPW)
    ny, nx = v.shape[:2]
    h = v.transpose(0, 1, 5, 6, 2, 3, 4).reshape(ny, nx, -1)
    s = sliding_window_view(_cell_means(prob), (NC, NC), axis=(0, 1))[:ny, :nx].reshape(ny, nx, -1)
    return np.concatenate([h, s], -1)


def warp_square(img: np.ndarray, box: Box, size: int) -> np.ndarray:
    """Crop a square box (may extend past the border) and resize to ``size``."""
    x1, y1, x2, _ = box
    k = size / (x2 - x1)
    M = np.float32([[k, 0, -x1 * k], [0, k, -y1 * k]])
    return cv2.warpAffine(img, M, (size, size), borderMode=cv2.BORDER_REPLICATE)


def window_feature(img: np.ndarray, prob: np.ndarray, box: Box) -> np.ndarray:
    """Same feature as ``level_features`` but for one arbitrary square box."""
    return level_features(warp_square(img, box, WIN), warp_square(prob, box, WIN))[0, 0]


def candidates(img: np.ndarray, prob: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All pyramid windows whose skin fraction >= TAU -> (features [n, D], boxes [n, 4])."""
    H, W = img.shape[:2]
    feats, boxes = [], []
    for s in SCALES:
        w2, h2 = round(W * s), round(H * s)
        if w2 < WIN or h2 < WIN:
            continue
        ms = cv2.resize(mask, (w2, h2), interpolation=cv2.INTER_AREA)
        frac = sliding_window_view(_cell_means(ms), (NC, NC), axis=(0, 1)).mean((2, 3))
        f = level_features(cv2.resize(img, (w2, h2)), cv2.resize(prob, (w2, h2)))
        ny, nx = f.shape[:2]
        keep = frac[:ny, :nx] >= TAU
        if not keep.any():
            continue
        ys, xs = np.nonzero(keep)
        x1, y1 = xs * CELL / s, ys * CELL / s
        feats.append(f[keep])
        boxes.append(np.stack([x1, y1, x1 + WIN / s, y1 + WIN / s], 1))
    if not feats:
        return np.zeros((0, feature_dim()), np.float32), np.zeros((0, 4))
    return np.vstack(feats), np.vstack(boxes)


def feature_dim() -> int:
    return BPW * BPW * 2 * 2 * 9 + NC * NC


def context(box: Box, W: int, H: int, linear_score: float) -> np.ndarray:
    """Position prior for the selector: centre x/y, size (relative to frame) and stage-2 score."""
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / H, linear_score], np.float32)


# ---------------------------------------------------------------- classifier features
def crop_feature(patch: np.ndarray) -> np.ndarray:
    g = to_gray(cv2.resize(patch, (64, 64), interpolation=cv2.INTER_AREA))
    return hog(g, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2-Hys").astype(np.float32)


def whole_feature(img: np.ndarray) -> np.ndarray:
    g = cv2.resize(to_gray(img), WHOLE_SIZE, interpolation=cv2.INTER_AREA)
    return hog(g, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2-Hys").astype(np.float32)


def hog_visual(patch: np.ndarray) -> np.ndarray:
    """HOG visualisation (uint8) of a hand crop, for the GUI / report."""
    g = to_gray(cv2.resize(patch, (128, 128), interpolation=cv2.INTER_AREA))
    _, vis = hog(g, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), visualize=True)
    return cv2.normalize(vis, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


# ---------------------------------------------------------------- box utilities
def square(box: Box, pad: float = 1.0) -> Box:
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * pad
    return cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / (union + 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, k: int, thr: float = 0.3) -> np.ndarray:
    kept: list[int] = []
    for i in np.argsort(-scores):
        if all(iou(boxes[i], boxes[j]) < thr for j in kept):
            kept.append(int(i))
            if len(kept) >= k:
                break
    return np.array(kept, int)


def jitter(box: Box, amt: float, rng: random.Random) -> Box:
    """Random shift/scale of a square box (train-time augmentation)."""
    x1, y1, x2, y2 = box
    s = x2 - x1
    cx = (x1 + x2) / 2 + rng.uniform(-amt, amt) * s
    cy = (y1 + y2) / 2 + rng.uniform(-amt, amt) * s
    k = s * rng.uniform(1 - amt, 1 + 1.5 * amt)
    return cx - k / 2, cy - k / 2, cx + k / 2, cy + k / 2


def flip_box(box: Box, W: int) -> Box:
    x1, y1, x2, y2 = box
    return W - x2, y1, W - x1, y2
