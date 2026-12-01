import cv2
import numpy as np

from objrec.rps import features as F


def _scene(seed=0):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur((rng.random((240, 320, 3)) * 255).astype(np.uint8), (0, 0), 3)
    prob = rng.random((240, 320)).astype(np.float32)
    return img, prob


def test_level_features_match_single_window():
    """Slicing the level HOG must give (almost) the same feature as computing one window."""
    img, prob = _scene()
    f = F.level_features(img, prob)
    assert f.shape[-1] == F.feature_dim()
    r, c = 3, 5  # window at cell (row 3, col 5)
    x, y = c * F.CELL, r * F.CELL
    single = F.window_feature(img, prob, (x, y, x + F.WIN, y + F.WIN))
    cos = f[r, c] @ single / (np.linalg.norm(f[r, c]) * np.linalg.norm(single))
    assert cos > 0.98
    # and it is the best match among all windows -> the indexing is right
    flat = f.reshape(-1, f.shape[-1])
    assert int(np.argmax(flat @ single)) == r * f.shape[1] + c


def test_candidates_respect_skin_fraction():
    img, prob = _scene()
    mask = np.zeros(prob.shape, np.float32)
    assert len(F.candidates(img, prob, mask)[1]) == 0  # no skin -> no windows
    mask[60:180, 100:220] = 1
    feats, boxes = F.candidates(img, prob, mask)
    assert len(boxes) > 0 and feats.shape == (len(boxes), F.feature_dim())
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    assert np.all((cx > 40) & (cx < 280) & (cy > 0) & (cy < 240))


def test_box_utils():
    assert F.square((0, 0, 40, 20)) == (0.0, -10.0, 40.0, 30.0)
    assert abs(F.iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-6
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], float)
    keep = F.nms(boxes, np.array([0.9, 0.8, 0.7]), k=5)
    assert list(keep) == [0, 2]
    assert F.flip_box((10, 0, 30, 5), 100) == (70, 0, 90, 5)


def test_skin_lut_learns_box_colour():
    img = np.full((100, 100, 3), (200, 50, 50), np.uint8)  # blue background (BGR)
    img[30:70, 30:70] = (120, 160, 220)  # skin-ish patch
    lut = F.fit_skin_lut([img], [(30, 30, 70, 70)])
    p = F.skin_prob(img, lut)
    # only the inner 2/3 of the box counts as skin, so the patch colour is not 100% skin
    assert p[50, 50] > F.SKIN_T and p[5, 5] < 0.1
    m = F.skin_mask(p)
    assert m[50, 50] == 1 and m[5, 5] == 0
