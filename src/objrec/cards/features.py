"""Classical computer-vision features and card rectification for Part C (playing cards).

Pipeline (100% classical CV, no deep learning):
1. Multi-cue segmentation combining local-smoothness + low-saturation masks,
   multi-threshold brightness masks, and Canny edges to isolate the playing
   card from textured backgrounds (pebbles, wood, carpet, brick, etc.).
2. Convex-hull 4-line intersection to recover exact perspective corners even
   when card corners are rounded.
3. Perspective warp into a canonical portrait frame (200 x 300).
4. Illumination-normalized grayscale + top-left / 180-deg bottom-right corner
   extraction + ink redness cue for separating red (H, D) vs black (C, S) suits.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import hog

WARP_W = 200
WARP_H = 300
FULL_W = 64
FULL_H = 96

# Corner template box (x1, y1, x2, y2) inside the 200x300 warped card.
CORNER_BOX = (4, 6, 44, 96)  # 40 x 90
# Slightly wider search window for translation-tolerant template matching.
CORNER_SEARCH = (0, 0, 54, 110)  # 54 x 110


def _line_intersection(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray) -> np.ndarray | None:
    """Intersection of lines (p1-p2) and (p3-p4), or None if nearly parallel."""
    d1 = p2 - p1
    d2 = p4 - p3
    denom = float(d1[0] * d2[1] - d1[1] * d2[0])
    if abs(denom) < 1e-5:
        return None
    diff = p3 - p1
    t = float(diff[0] * d2[1] - diff[1] * d2[0]) / denom
    return p1 + t * d1


def fit_card_quad(cnt: np.ndarray) -> np.ndarray:
    """Fit a 4-corner perspective quadrilateral to a card contour.

    Playing cards have 4 straight sides and 4 rounded corners. When ``approxPolyDP``
    on the convex hull yields 4 vertices directly we use them; when rounded corners
    yield 5-12 vertices we take the 4 longest edges in cyclic order and intersect
    adjacent lines to recover the sharp perspective corners.
    """
    hull = cv2.convexHull(cnt)
    peri = cv2.arcLength(hull, True)

    for eps in (0.02, 0.03, 0.04, 0.05):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype(np.float32)

    # Intersect the 4 longest edges of a finer polygon approximation.
    approx = cv2.approxPolyDP(hull, 0.012 * peri, True).reshape(-1, 2).astype(np.float32)
    n = len(approx)
    if 4 <= n <= 16:
        edges = []
        for i in range(n):
            p1 = approx[i]
            p2 = approx[(i + 1) % n]
            length = float(np.linalg.norm(p2 - p1))
            edges.append((length, i, p1, p2))
        top4 = sorted(edges, key=lambda e: e[0], reverse=True)[:4]
        top4.sort(key=lambda e: e[1])  # restore cyclic order around hull
        corners = []
        ok = True
        for k in range(4):
            _, _, p1, p2 = top4[k]
            _, _, p3, p4 = top4[(k + 1) % 4]
            pt = _line_intersection(p1, p2, p3, p4)
            if pt is None:
                ok = False
                break
            corners.append(pt)
        if ok:
            quad = np.array(corners, dtype=np.float32)
            # Sanity check: quad should not blow up far outside the contour bbox.
            x, y, bw, bh = cv2.boundingRect(hull)
            pad = max(bw, bh) * 0.35
            if (
                quad[:, 0].min() >= x - pad
                and quad[:, 0].max() <= x + bw + pad
                and quad[:, 1].min() >= y - pad
                and quad[:, 1].max() <= y + bh + pad
                and cv2.isContourConvex(quad.astype(np.int32))
            ):
                return quad

    return cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)


def order_quad_portrait(quad: np.ndarray) -> np.ndarray:
    """Order 4 corners clockwise (TL, TR, BR, BL) with the top edge being shorter (portrait)."""
    pts = quad.reshape(4, 2).astype(np.float32)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]  # clockwise in image coords (y down)
    d01 = float(np.linalg.norm(pts[1] - pts[0]))
    d12 = float(np.linalg.norm(pts[2] - pts[1]))
    if d01 > d12:
        pts = np.roll(pts, -1, axis=0)
    return pts


def detect_card_quad(img_bgr: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]:
    """Detect the playing card quadrilateral in ``img_bgr``.

    Returns ``(quad_4x2_float32 | None, winning_mask_uint8)``.
    """
    H, W = img_bgr.shape[:2]
    scale = min(1.0, 360.0 / max(H, W))
    if scale < 1.0:
        im = cv2.resize(img_bgr, (int(round(W * scale)), int(round(H * scale))), interpolation=cv2.INTER_AREA)
    else:
        im = img_bgr
    h, w = im.shape[:2]
    img_area = float(h * w)

    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    S, V = hsv[:, :, 1], hsv[:, :, 2]

    # Fast 5x5 local standard deviation (flat card paper has very low local std).
    gf = gray.astype(np.float32)
    mu = cv2.boxFilter(gf, -1, (5, 5))
    mu2 = cv2.boxFilter(gf * gf, -1, (5, 5))
    lstd = np.sqrt(np.maximum(mu2 - mu * mu, 0.0))

    k3 = np.ones((3, 3), np.uint8)
    k5 = np.ones((5, 5), np.uint8)
    k7 = np.ones((7, 7), np.uint8)

    masks: list[np.ndarray] = []

    # 1. Smooth low-saturation regions (strongly suppresses pebbles, brick, wood).
    for std_max in (6.5, 11.5):
        for s_max in (38, 68):
            m = ((lstd < std_max) & (S < s_max) & (V > 70)).astype(np.uint8) * 255
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k3)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k7)
            masks.append(m)

    # 2. High-brightness low-saturation masks with morphological OPEN to sever pebble bridges.
    for v_min in (130, 175, 210, 238):
        m = ((S < 55) & (V > v_min)).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k5)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k5)
        masks.append(m)

    # 3. Face-card friendly masks: CLOSE without prior OPEN keeps thin white borders around J/Q/K intact.
    for v_min in (120, 170, 215):
        m = ((S < 65) & (V > v_min)).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k7)
        masks.append(m)

    # 4. Canny edge contours (closed to preserve full outer card boundary on colorful face cards).
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    for lo, hi in ((30, 100), (55, 155)):
        e = cv2.Canny(blur, lo, hi)
        e = cv2.dilate(e, k3, iterations=1)
        masks.append(e)
        masks.append(cv2.morphologyEx(e, cv2.MORPH_CLOSE, k5))

    best_score = -1e9
    best_quad: np.ndarray | None = None
    best_mask = masks[0]

    for strict in (True, False):
        min_fill = 0.70 if strict else 0.52
        for mask in masks:
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in cnts:
                area = cv2.contourArea(cnt)
                if area < 0.018 * img_area or area > 0.88 * img_area:
                    continue
                rect = cv2.minAreaRect(cnt)
                (_, _), (rw, rh), _ = rect
                if rw < 15 or rh < 15:
                    continue
                ratio = max(rw, rh) / min(rw, rh)
                if not (1.12 <= ratio <= 2.25):
                    continue
                fill = area / max(rw * rh, 1.0)
                if fill < min_fill:
                    continue

                quad = fit_card_quad(cnt)
                q_mask = np.zeros((h, w), np.uint8)
                cv2.fillConvexPoly(q_mask, quad.astype(np.int32), 255)
                in_mask = cv2.erode(q_mask, k5)
                if in_mask.sum() == 0:
                    continue
                vals = in_mask > 0
                frac_smooth = float((lstd[vals] < 12.0).mean())
                frac_neutral = float(((S[vals] < 58) & (V[vals] > 75)).mean())
                # Also check border strip whiteness (cards always have a clean white border,
                # even for face cards J/Q/K whose center is colorful).
                inner_core = cv2.erode(in_mask, np.ones((15, 15), np.uint8))
                border_ring = (in_mask > 0) & (inner_core == 0)
                frac_border = (
                    float(((S[border_ring] < 60) & (V[border_ring] > 75)).mean())
                    if border_ring.any()
                    else frac_neutral
                )

                ratio_err = abs(ratio - 1.52)
                # Weight border whiteness strongly so colorful face cards (J, Q, K) are not penalized.
                score = (
                    2.4 * fill
                    + 1.0 * frac_neutral
                    + 2.6 * frac_border
                    + 1.4 * frac_smooth
                    - 1.8 * ratio_err
                )
                if score > best_score:
                    best_score = score
                    best_quad = quad
                    best_mask = mask
        if best_quad is not None:
            break

    if best_quad is not None:
        best_quad = best_quad / scale
    return best_quad, best_mask


def warp_card(img_bgr: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Perspective-warp the detected card quadrilateral into a 200x300 portrait image."""
    src = order_quad_portrait(quad)
    dst = np.array(
        [[0, 0], [WARP_W - 1, 0], [WARP_W - 1, WARP_H - 1], [0, WARP_H - 1]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img_bgr, M, (WARP_W, WARP_H), flags=cv2.INTER_LINEAR)


def normalize_gray(warped_bgr: np.ndarray) -> np.ndarray:
    """Illumination-normalized float32 grayscale in [0, 1] using paper-white percentile."""
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    white = float(np.percentile(gray, 92))
    white = max(white, 40.0)
    return np.clip(gray / white, 0.0, 1.0)


def extract_corner_patches(norm_gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (top_left_search, bottom_right_180_search) patches for template matching."""
    x1, y1, x2, y2 = CORNER_SEARCH
    tl = norm_gray[y1:y2, x1:x2]
    rot180 = np.ascontiguousarray(norm_gray[::-1, ::-1])
    br = rot180[y1:y2, x1:x2]
    return tl, br


def extract_corner_template(norm_gray: np.ndarray) -> np.ndarray:
    """Extract the tighter (40x90) top-left corner region for building templates."""
    x1, y1, x2, y2 = CORNER_BOX
    return norm_gray[y1:y2, x1:x2].copy()


def extract_full_template(norm_gray: np.ndarray) -> np.ndarray:
    """Downscale the normalized warped card to (64x96) for full-card NCC & HOG."""
    return cv2.resize(norm_gray, (FULL_W, FULL_H), interpolation=cv2.INTER_AREA)


def hog_feature(full_img: np.ndarray) -> np.ndarray:
    """Extract HOG descriptor (Slide 26) from a (96x64) illumination-normalized card."""
    return hog(
        full_img,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)


def hog_visual(full_img: np.ndarray) -> np.ndarray:
    """Render HOG gradient orientation map as a uint8 BGR image for GUI inspection."""
    _, vis = hog(
        full_img,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=True,
    )
    vis = vis / (vis.max() + 1e-8)
    vis_u8 = (np.clip(vis, 0.0, 1.0) * 255).astype(np.uint8)
    vis_big = cv2.resize(vis_u8, (WARP_W, WARP_H), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(vis_big, cv2.COLOR_GRAY2BGR)


def ink_redness(warped_bgr: np.ndarray) -> float:
    """Measure redness of ink pixels in the rank/suit corners (with wider search area).

    Red suits (Hearts, Diamonds) have strong positive (R - max(G, B)) on dark/ink
    pixels, whereas Black suits (Clubs, Spades) have near-zero redness. Using the
    corner regions avoids being fooled by red robes on black face cards (JC/QC/KC/JS/QS/KS).
    """
    x1, y1, x2, y2 = CORNER_SEARCH
    rot180 = warped_bgr[::-1, ::-1]
    patches = [warped_bgr[y1:y2, x1:x2], rot180[y1:y2, x1:x2]]

    scores = []
    for p in patches:
        b = p[:, :, 0].astype(np.float32)
        g = p[:, :, 1].astype(np.float32)
        r = p[:, :, 2].astype(np.float32)
        gray = 0.114 * b + 0.587 * g + 0.299 * r
        white = max(float(np.percentile(gray, 92)), 40.0)
        # Ink pixels are noticeably darker than paper white
        ink = gray < (0.82 * white)
        if ink.sum() < 12:
            continue
        red_excess = np.maximum(0.0, r[ink] - np.maximum(g[ink], b[ink])) / white
        # Top 35% reddest ink pixels avoids dilution by border/shadow artifacts
        k = max(1, int(0.35 * len(red_excess)))
        scores.append(float(np.sort(red_excess)[-k:].mean()))
    return float(max(scores)) if scores else 0.0


def is_red_label(label: str) -> bool:
    return label.endswith("H") or label.endswith("D")
