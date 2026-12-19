"""Train-only "webcam" augmentation for YOLO (Part D / bonus F).

Why: the card dataset is synthetic. Every card is the same crisp, flat-colour design
and no image is blurred, noisy, compressed or colour-shifted. A model fine-tuned on it
detects real cards in front of a webcam but confuses the suits (hearts / spades /
clubs differ only by fine curves that webcam blur and compression wash out).

What: :class:`WebcamDegrade` applies random *photometric* degradations that imitate a
webcam, to the training images only. Geometry is untouched, so the YOLO labels stay
valid. It runs inside the Ultralytics training pipeline, after mosaic / affine and
before the HSV jitter, so every epoch sees a new random degradation of every image
(no extra files on disk). Validation and test images are never degraded.

Degradations (each with its own probability; ~20 % of the images stay clean so sharp
images are still recognised):

    lighting    soft shadow gradient, glare blobs that wash out part of the card
    colour      white balance (per-channel gain), gamma, contrast / brightness, saturation
    optics      down-then-up resampling (low resolution), one of Gaussian / motion blur
    sensor      luminance + chroma noise
    codec       JPEG compression artefacts

Randomness uses the global ``random`` / ``numpy.random`` generators, which Ultralytics
seeds in every dataloader worker, so workers produce different samples.

Preview what it does (writes a before/after montage, used in the report)::

    uv run python -m objrec.yolo.augment --problem cards --n 8
"""

from __future__ import annotations

import argparse
import random

import cv2
import numpy as np

# ----------------------------------------------------------------------------- primitives


def resample(img: np.ndarray, factor: float) -> np.ndarray:
    """Shrink by ``factor`` then enlarge back: loses fine detail like a low-resolution sensor."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(8, int(w / factor)), max(8, int(h / factor))), interpolation=cv2.INTER_AREA)
    up = random.choice((cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_NEAREST))
    return cv2.resize(small, (w, h), interpolation=up)


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), sigma)


def motion_blur(img: np.ndarray, length: int, angle: float) -> np.ndarray:
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
    k = cv2.warpAffine(k, rot, (length, length))
    s = k.sum()
    return cv2.filter2D(img, -1, k / s) if s > 0 else img


def add_noise(img: np.ndarray, sigma: float) -> np.ndarray:
    h, w = img.shape[:2]
    luma = np.random.randn(h, w, 1).astype(np.float32) * sigma
    chroma = np.random.randn(h, w, 3).astype(np.float32) * (0.35 * sigma)
    return np.clip(img.astype(np.float32) + luma + chroma, 0, 255).astype(np.uint8)


def jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img


def colour_shift(img: np.ndarray) -> np.ndarray:
    """White balance, gamma, contrast / brightness and saturation, in one float pass."""
    x = img.astype(np.float32) / 255.0
    x *= np.array([random.uniform(0.8, 1.2) for _ in range(3)], np.float32)  # per-channel gain (BGR)
    x = np.clip(x, 0, 1) ** random.uniform(0.7, 1.5)
    x = (x - 0.5) * random.uniform(0.7, 1.3) + 0.5 + random.uniform(-0.12, 0.12)
    gray = x.mean(axis=2, keepdims=True)
    x = gray + (x - gray) * random.uniform(0.55, 1.2)  # desaturate: red / black drift toward grey
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def glare(img: np.ndarray) -> np.ndarray:
    """1-2 soft white blobs: a lamp / window reflecting on the card surface."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mask = np.zeros((h, w), np.float32)
    for _ in range(random.randint(1, 2)):
        cx, cy = random.uniform(0, w), random.uniform(0, h)
        sx, sy = random.uniform(0.08, 0.3) * w, random.uniform(0.08, 0.3) * h
        mask = np.maximum(mask, np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2)))
    alpha = (mask * random.uniform(0.3, 0.75))[..., None]
    return (img * (1 - alpha) + 255 * alpha).astype(np.uint8)


def shade(img: np.ndarray) -> np.ndarray:
    """Linear light falloff across the image (uneven lighting / hand shadow)."""
    h, w = img.shape[:2]
    a = random.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = (xx / w - 0.5) * np.cos(a) + (yy / h - 0.5) * np.sin(a)  # about -0.7 .. 0.7
    gain = 1.0 - random.uniform(0.12, 0.4) * np.clip(t + 0.5, 0, 1)
    return np.clip(img.astype(np.float32) * gain[..., None], 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- pipeline

# probability of each stage, given that the image is degraded at all
PROBS = dict(shade=0.2, glare=0.2, colour=0.6, resample=0.45, blur=0.45, noise=0.35, jpeg=0.5)


def degrade(img: np.ndarray, p: float = 0.8) -> np.ndarray:
    """Return a webcam-like degraded copy of a uint8 BGR image (same size)."""
    if random.random() >= p:
        return img
    out = img
    if random.random() < PROBS["shade"]:
        out = shade(out)
    if random.random() < PROBS["glare"]:
        out = glare(out)
    if random.random() < PROBS["colour"]:
        out = colour_shift(out)
    if random.random() < PROBS["resample"]:
        out = resample(out, random.uniform(1.3, 2.5))
    if random.random() < PROBS["blur"]:  # at most ONE blur type, so the card stays recognisable
        if random.random() < 0.6:
            out = gaussian_blur(out, random.uniform(0.6, 2.0))
        else:
            out = motion_blur(out, random.choice((5, 9, 13, 17)), random.uniform(0, 180))
    if random.random() < PROBS["noise"]:
        out = add_noise(out, random.uniform(2.0, 9.0))
    if random.random() < PROBS["jpeg"]:
        out = jpeg(out, random.randint(25, 80))
    return out


class WebcamDegrade:
    """Ultralytics transform: degrades ``labels["img"]`` and leaves the boxes alone."""

    def __init__(self, p: float = 0.8) -> None:
        self.p = p

    def __call__(self, labels: dict) -> dict:
        labels["img"] = degrade(labels["img"], self.p)
        return labels


# Ultralytics hyper-parameters used together with WebcamDegrade ("webcam" preset).
# Conservative geometry: rotate / shear / perspective would loosen the card boxes.
WEBCAM_HYP = dict(
    scale=0.6,  # default 0.5: cards also appear smaller, as when held further from the camera
    hsv_v=0.5,  # default 0.4: slightly stronger brightness jitter
)


def add_to_transforms(compose, p: float):
    """Insert WebcamDegrade before the HSV jitter (and so before Format) of an Ultralytics Compose."""
    tf = compose.transforms
    if any(isinstance(t, WebcamDegrade) for t in tf):
        return compose
    i = next(k for k, t in enumerate(tf) if type(t).__name__ == "RandomHSV")
    tf.insert(i, WebcamDegrade(p))
    return compose


class _RebuildWithDegrade:
    """Replaces ``dataset.build_transforms``.

    Ultralytics rebuilds the transforms when it closes mosaic for the last ``close_mosaic``
    epochs; without this wrapper the degradation would silently vanish for those epochs.
    A class (not a closure) so the dataset stays picklable for spawned dataloader workers.
    """

    def __init__(self, original, p: float) -> None:
        self.original, self.p = original, p

    def __call__(self, hyp):
        return add_to_transforms(self.original(hyp), self.p)


def make_trainer(p: float = 0.8):
    """A DetectionTrainer whose TRAIN dataset gets WebcamDegrade; the valid dataset is untouched."""
    from ultralytics.models.yolo.detect import DetectionTrainer

    class WebcamTrainer(DetectionTrainer):
        def build_dataset(self, img_path, mode="train", batch=None):
            dataset = super().build_dataset(img_path, mode, batch)
            if mode == "train":
                add_to_transforms(dataset.transforms, p)
                dataset.build_transforms = _RebuildWithDegrade(dataset.build_transforms, p)
            return dataset

    return WebcamTrainer


# ----------------------------------------------------------------------------- preview


def preview(problem: str, n: int, out_path: str, seed: int = 0) -> None:
    from objrec.data import load_split

    random.seed(seed)
    np.random.seed(seed)
    samples = load_split(problem, "train")
    picks = random.sample(range(len(samples)), n)
    rows = []
    for i in picks:
        img = samples[i].load()
        s = 360 / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        bad = degrade(img, p=1.0)
        rows.append(np.hstack([img, bad]))
    cols = [np.vstack(rows[k : k + 4]) for k in range(0, n, 4)]
    h = max(c.shape[0] for c in cols)
    cols = [cv2.copyMakeBorder(c, 0, h - c.shape[0], 0, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for c in cols]
    cv2.imwrite(out_path, np.hstack(cols))
    print(f"Saved {out_path}  (left = original train image, right = degraded copy)")


def main() -> None:
    from objrec.config import OUTPUTS_DIR, PROBLEMS

    p = argparse.ArgumentParser(description="Preview the train-only webcam augmentation.")
    p.add_argument("--problem", choices=PROBLEMS, default="cards")
    p.add_argument("--n", type=int, default=8, help="number of train images (multiple of 4)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(OUTPUTS_DIR / "augment_preview.jpg"))
    a = p.parse_args()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    preview(a.problem, a.n, a.out, a.seed)


if __name__ == "__main__":
    main()
