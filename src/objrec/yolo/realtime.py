"""Bonus F: real-time YOLO recognition from a webcam, for both problems.

Shows every detection (bounding box, class label, confidence) on the live
camera view, using the conf/IoU thresholds selected on the valid split.

Usage::

    uv run objrec-realtime                 # default camera, starts with rock-paper-scissors
    uv run objrec-realtime --problem cards --camera 1

Keys:
    r / c   switch to rock-paper-scissors / playing cards
    n       next test condition (label used for snapshots, see CONDITIONS)
    e       type the true label of what the camera sees (terminal prompt), e.g. 7H or rock;
            it is stored with every snapshot and the HUD shows OK / WRONG. Empty = clear.
    s       save a snapshot (raw frame, annotated frame, detections -> log.jsonl)
    v       start / stop recording a video clip
    q, Esc  quit

Snapshots and clips go to ``outputs/realtime/<problem>/<condition>/`` and are
meant as documentation for the report (variation in lighting, orientation,
distance, background, motion; plus failure cases). Copy the ones you use into
the repository's test-material folder.

The frame is NOT mirrored before inference: a mirrored card has unreadable
indices, which the model never saw during training.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from objrec.config import OUTPUTS_DIR, PROBLEMS
from objrec.yolo.recognizer import load_params, weights_path

CONDITIONS = [
    "normal",
    "dim_light",
    "bright_light",
    "backlight",
    "near",
    "far",
    "rotated",
    "moving",
    "cluttered_background",
    "partial_occlusion",
]
WINDOW = "IF4073 real-time YOLO"


class Detector:
    """Both YOLO models are loaded once so switching problems is instant."""

    def __init__(self) -> None:
        from ultralytics import YOLO

        self.models, self.params = {}, {}
        for p in PROBLEMS:
            self.models[p] = YOLO(str(weights_path(p)))
            self.params[p] = load_params(p)
            self.models[p].predict(np.zeros((64, 64, 3), np.uint8), imgsz=self.params[p]["imgsz"], verbose=False)

    def __call__(self, problem: str, frame: np.ndarray):
        prm = self.params[problem]
        t0 = time.perf_counter()
        res = self.models[problem].predict(frame, conf=prm["conf"], iou=prm["iou"], imgsz=prm["imgsz"], verbose=False)[0]
        return res, (time.perf_counter() - t0) * 1000


def detections(res) -> list[dict]:
    out = []
    if res.boxes is not None:
        for xyxy, conf, cls in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()):
            out.append({"label": res.names[int(cls)], "conf": round(conf, 4), "xyxy": [round(v, 1) for v in xyxy]})
    return sorted(out, key=lambda d: -d["conf"])


def draw_hud(img: np.ndarray, lines: list[str], recording: bool) -> None:
    y = 24
    for text in lines:
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        y += 24
    if recording:
        cv2.circle(img, (img.shape[1] - 20, 20), 8, (0, 0, 255), -1)


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(index)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {index}. Try --camera 1")
    return cap


def run(problem: str, camera: int, width: int, height: int, out_dir: Path) -> None:
    print("Loading YOLO models ...")
    det = Detector()
    cap = open_camera(camera, width, height)
    cond_i = 0
    expected: str | None = None
    writer, clip_path = None, None
    frame_times: deque[float] = deque(maxlen=30)
    print(__doc__.split("Keys:")[1].split("Snapshots")[0])

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera frame grab failed")
            break
        t_frame = time.perf_counter()
        res, infer_ms = det(problem, frame)
        annotated = res.plot()  # boxes + "label conf" for every detection
        dets = detections(res)
        frame_times.append(t_frame)
        fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0]) if len(frame_times) > 1 else 0.0

        top = f"{dets[0]['label']} ({dets[0]['conf']:.2f})" if dets else "no detection"
        hud = [
            f"problem: {problem}  [r/c]   condition: {CONDITIONS[cond_i]}  [n]",
            f"top: {top}   boxes: {len(dets)}",
            f"inference {infer_ms:.0f} ms   {fps:.1f} FPS",
        ]
        if expected:
            ok = bool(dets) and dets[0]["label"].lower() == expected.lower()
            hud.append(f"expected: {expected}  ->  {'OK' if ok else 'WRONG'}   [e]")
        shown = annotated.copy()
        draw_hud(shown, hud, writer is not None)
        if writer is not None:
            writer.write(annotated)
        cv2.imshow(WINDOW, shown)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key in (ord("r"), ord("c")):
            new = "rps" if key == ord("r") else "cards"
            if new != problem and writer is not None:
                writer.release(); writer = None
                print(f"Saved clip -> {clip_path}")
            if new != problem:
                expected = None  # the true label belongs to the other problem
            problem = new
        elif key == ord("e"):
            ans = input(f"\nTrue label for {problem} (empty = clear): ").strip()
            expected = ans or None
            print(f"expected = {expected}")
        elif key == ord("n"):
            cond_i = (cond_i + 1) % len(CONDITIONS)
        elif key == ord("s"):
            d = out_dir / problem / CONDITIONS[cond_i]
            d.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            cv2.imwrite(str(d / f"{stamp}_raw.jpg"), frame)
            cv2.imwrite(str(d / f"{stamp}_det.jpg"), annotated)
            rec = {"time": stamp, "problem": problem, "condition": CONDITIONS[cond_i],
                   "inference_ms": round(infer_ms, 1), "fps": round(fps, 1), "detections": dets,
                   "expected": expected, "note": ""}  # press e to set expected; edit note afterwards
            with open(out_dir / "log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"Snapshot -> {d / stamp}_*.jpg   top: {top}")
        elif key == ord("v"):
            if writer is None:
                d = out_dir / problem / CONDITIONS[cond_i]
                d.mkdir(parents=True, exist_ok=True)
                clip_path = d / f"{datetime.now():%Y%m%d_%H%M%S}.mp4"
                h, w = annotated.shape[:2]
                writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), max(5.0, round(fps) or 10), (w, h))
                print(f"Recording -> {clip_path}")
            else:
                writer.release(); writer = None
                print(f"Saved clip -> {clip_path}")

    if writer is not None:
        writer.release()
        print(f"Saved clip -> {clip_path}")
    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    p = argparse.ArgumentParser(description="Real-time YOLO detection from a webcam (rock-paper-scissors and playing cards).")
    p.add_argument("--problem", choices=PROBLEMS, default="rps")
    p.add_argument("--camera", type=int, default=0, help="camera index (0 = default webcam)")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--out", type=Path, default=OUTPUTS_DIR / "realtime", help="where snapshots / clips go")
    a = p.parse_args()
    run(a.problem, a.camera, a.width, a.height, a.out)


if __name__ == "__main__":
    main()
