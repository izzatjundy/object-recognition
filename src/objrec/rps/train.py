"""Part B: fit the classical rock-paper-scissors models.

Data usage:
* train: skin model, linear window SVM (+ hard-negative mining), hand
  selector, crop classifier, whole-image classifier. Augmentation (horizontal
  flips, box jitter) is applied to train only.
* valid: only to choose the fusion weight between the crop and whole-image
  classifiers (and to report valid metrics).
* test: not used.

Usage::

    uv run objrec-train-rps

Output: models/rps_classical.joblib
"""

from __future__ import annotations

import argparse
import gc
import random
import shutil
import time

import cv2
import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from objrec.config import MODELS_DIR, OUTPUTS_DIR
from objrec.data import bbox_to_xyxy, class_names, load_split
from objrec.rps import features as F

MODEL_PATH = MODELS_DIR / "rps_classical.joblib"
CACHE_DIR = OUTPUTS_DIR / "rps_cache"  # per-stage results, so an interrupted run can resume
SEED = 4073

LIN_C = 0.01  # linear window SVM regularisation
MINING_ROUNDS = 2
HARD_PER_IMAGE = 8
RANDOM_NEG_PER_IMAGE = 12
SEL_PCA = 128
SEL_C = 10.0
CROP_JITTER, CROP_COPIES, CROP_C = 0.35, 8, 1.0
WHOLE_C = 10.0
CLF_PCA = 200  # PCA before the gesture SVMs keeps the saved model small
ALPHAS = [round(a, 1) for a in np.linspace(0, 1, 11)]


def load_resized(split: str) -> list[tuple[np.ndarray, F.Box, str]]:
    out = []
    for s in load_split("rps", split):
        img, _ = F.resize_max(s.load())
        h, w = img.shape[:2]
        out.append((img, bbox_to_xyxy(s.bbox, w, h), s.label))
    return out


def fit_linear(X: np.ndarray, y: np.ndarray) -> SGDClassifier:
    """Linear SVM (hinge loss) trained with SGD: same objective as LinearSVC, much less memory."""
    return SGDClassifier(loss="hinge", alpha=1.0 / (LIN_C * len(y)), max_iter=50, tol=1e-4, random_state=SEED).fit(X, y)


def linear_scores(lin: SGDClassifier, X: np.ndarray) -> np.ndarray:
    return X @ lin.coef_.ravel().astype(np.float32) + np.float32(lin.intercept_[0])


def zscore(d: np.ndarray) -> np.ndarray:
    """Per-sample standardisation of SVM decision values, so the two classifiers can be averaged."""
    return (d - d.mean(-1, keepdims=True)) / (d.std(-1, keepdims=True) + 1e-6)


def train_window_svm(train, probs, masks, rng):
    """Stage 2: hand-vs-background linear SVM on HOG + skin grid, with hard-negative mining."""
    X, y = [], []
    for (img, box, _), prob, mask in zip(train, probs, masks):
        W = img.shape[1]
        sq = F.square(box)
        for k in range(3):
            b = sq if k == 0 else F.jitter(sq, 0.08, rng)
            X.append(F.window_feature(img, prob, b))
            X.append(F.window_feature(cv2.flip(img, 1), cv2.flip(prob, 1), F.flip_box(b, W)))
            y += [1, 1]
        f, bx = F.candidates(img, prob, mask)
        neg = [i for i in range(len(bx)) if F.iou(bx[i], sq) < 0.3]
        for i in rng.sample(neg, min(RANDOM_NEG_PER_IMAGE, len(neg))):
            X.append(f[i])
            y.append(0)
    X, y = np.array(X, np.float32), np.array(y)
    lin = fit_linear(X, y)
    for r in range(MINING_ROUNDS):
        hard = []
        for (img, box, _), prob, mask in zip(train, probs, masks):
            f, bx = F.candidates(img, prob, mask)
            if not len(bx):
                continue
            sc = linear_scores(lin, f)
            sq = F.square(box)
            taken = 0
            for j in np.argsort(-sc)[:200]:
                if taken >= HARD_PER_IMAGE:
                    break
                if F.iou(bx[j], sq) < 0.3:
                    hard.append(f[j])
                    taken += 1
        X = np.vstack([X, np.array(hard, np.float32)])
        y = np.concatenate([y, np.zeros(len(hard), int)])
        lin = fit_linear(X, y)
        print(f"  mining round {r + 1}: +{len(hard)} hard negatives (total {len(y)})", flush=True)
    return lin


def train_selector(train, probs, masks, lin, rng):
    """Stage 3: RBF SVM that picks the hand among the top-K windows (appearance + position prior)."""
    A, C, y = [], [], []
    for (img, box, _), prob, mask in zip(train, probs, masks):
        H, W = img.shape[:2]
        sq = F.square(box)
        f, bx = F.candidates(img, prob, mask)
        if len(bx):
            sc = linear_scores(lin, f)
            for j in F.nms(bx, sc, F.TOPK):
                o = F.iou(bx[j], sq)
                if o >= 0.5 or o < 0.3:  # skip ambiguous partial overlaps
                    A.append(f[j]); C.append(F.context(bx[j], W, H, sc[j])); y.append(int(o >= 0.5))
        for k in range(2):
            b = sq if k == 0 else F.jitter(sq, 0.08, rng)
            fw = F.window_feature(img, prob, b)
            A.append(fw); C.append(F.context(b, W, H, float(linear_scores(lin, fw[None])[0]))); y.append(1)
    A, C, y = np.array(A, np.float32), np.array(C, np.float32), np.array(y)
    print(f"  selector samples: {y.sum()} hand / {(y == 0).sum()} background", flush=True)
    app = make_pipeline(StandardScaler(), PCA(SEL_PCA, random_state=SEED)).fit(A)
    svm = make_pipeline(StandardScaler(), SVC(C=SEL_C, gamma="scale")).fit(np.hstack([app.transform(A), C]), y)
    return app, svm


def train_crop_classifier(train, rng):
    """Gesture classifier on hand crops; heavy box jitter so it tolerates imprecise windows."""
    X, y = [], []
    for img, box, lab in train:
        sq = F.square(box)
        for k in range(CROP_COPIES):
            b = sq if k == 0 else F.jitter(sq, CROP_JITTER, rng)
            p = F.warp_square(img, b, F.CROP_SIZE)
            X += [F.crop_feature(p), F.crop_feature(cv2.flip(p, 1))]
            y += [lab, lab]
    return make_pipeline(StandardScaler(), PCA(CLF_PCA, random_state=SEED), SVC(C=CROP_C, gamma="scale")).fit(np.array(X), y)


def train_whole_classifier(train):
    X = [F.whole_feature(img) for img, _, _ in train] + [F.whole_feature(cv2.flip(img, 1)) for img, _, _ in train]
    y = [lab for _, _, lab in train] * 2
    return make_pipeline(StandardScaler(), PCA(CLF_PCA, random_state=SEED), SVC(C=WHOLE_C, gamma="scale")).fit(np.array(X), y)


def cached(name: str, title: str, fn):
    """Run a training stage once; reuse its result from outputs/rps_cache/ on later runs."""
    path = CACHE_DIR / f"{name}.joblib"
    if path.is_file():
        print(f"{title}: loaded from cache", flush=True)
        return joblib.load(path)
    print(f"{title} ...", flush=True)
    result = fn()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(result, path)
    gc.collect()
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Train the classical RPS models (train split only).")
    p.add_argument("--fresh", action="store_true", help="ignore cached stages in outputs/rps_cache/")
    args = p.parse_args()
    if args.fresh and CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR)

    np.random.seed(SEED)
    t0 = time.perf_counter()
    print("Loading train/valid ...", flush=True)
    train, valid = load_resized("train"), load_resized("valid")

    print("Fitting skin model ...", flush=True)
    lut = F.fit_skin_lut([i for i, _, _ in train], [b for _, b, _ in train])
    probs = [F.skin_prob(i, lut) for i, _, _ in train]
    masks = [F.skin_mask(p) for p in probs]

    # Each stage has its own seed and is cached, so an interrupted run resumes
    # and still produces exactly the same model as an uninterrupted one.
    lin = cached("stage2_window_svm", "Training window SVM (stage 2)",
                 lambda: train_window_svm(train, probs, masks, random.Random(SEED)))
    sel_app, sel_svm = cached("stage3_selector", "Training hand selector (stage 3)",
                              lambda: train_selector(train, probs, masks, lin, random.Random(SEED + 1)))
    crop_clf = cached("crop_classifier", "Training crop gesture classifier",
                      lambda: train_crop_classifier(train, random.Random(SEED + 2)))
    whole_clf = cached("whole_classifier", "Training whole-image classifier", lambda: train_whole_classifier(train))
    assert list(crop_clf.classes_) == list(whole_clf.classes_) == class_names("rps")

    model = {
        "version": 1,
        "classes": list(crop_clf.classes_),
        "skin_lut": lut,
        "linear": {"coef": lin.coef_.ravel().astype(np.float32), "intercept": np.float32(lin.intercept_[0])},
        "selector_app": sel_app,
        "selector_svm": sel_svm,
        "crop_clf": crop_clf,
        "whole_clf": whole_clf,
        "alpha": 0.5,
    }

    # ---- choose fusion weight on valid ----
    from objrec.rps.classical import RPSClassical

    rec = RPSClassical(model=model)
    print("Choosing fusion weight on valid ...", flush=True)
    dcs, dws, hits = [], [], []
    for img, box, _ in valid:
        out = rec.run(img, with_steps=False)
        dcs.append(out["crop_scores"]); dws.append(out["whole_scores"])
        hits.append(out["box"] is not None and F.iou(out["box"], F.square(box)) >= 0.4)
    dcs, dws = np.array(dcs), np.array(dws)
    gts = [lab for _, _, lab in valid]
    classes = np.array(model["classes"])
    rows = []
    for a in ALPHAS:
        pred = classes[(a * zscore(dcs) + (1 - a) * zscore(dws)).argmax(1)]
        rows.append((a, accuracy_score(gts, pred), f1_score(gts, pred, labels=list(classes), average="macro")))
    best = max(rows, key=lambda r: (round(r[1], 6), round(r[2], 6), -abs(r[0] - 0.5)))
    model["alpha"] = best[0]
    model["valid"] = {"accuracy": round(best[1], 4), "macro_f1": round(best[2], 4), "hand_hit_rate": round(float(np.mean(hits)), 4)}
    model["alpha_sweep"] = [{"alpha": a, "accuracy": round(acc, 4), "macro_f1": round(f1, 4)} for a, acc, f1 in rows]

    print("\nalpha  acc    F1   (alpha=0: whole image only, 1: hand crop only)")
    for a, acc, f1 in rows:
        print(f" {a:.1f}  {acc:.3f}  {f1:.3f}{'  <- chosen' if a == best[0] else ''}")
    print(f"Hand found (IoU>=0.4) on valid: {np.mean(hits):.3f}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    print(f"\nSaved -> {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
