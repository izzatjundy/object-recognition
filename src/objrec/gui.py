"""Desktop GUI for Tugas 4 IF4073 Object Recognition (PySide6).

Integrates all 4 combinations + Bonus F live webcam:
  - Rock-Paper-Scissors (Classical & YOLO)
  - Playing Cards 52-class (Classical & YOLO)
  - Live Camera (YOLO real-time detection, snapshots & recording)

Launch with:
    uv run objrec-gui
"""

from __future__ import annotations

import json
import random
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QSize, Qt, QThread, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from objrec.config import DATA_DIR, IMAGE_EXTS, OUTPUTS_DIR, Method, Problem
from objrec.data import imread, load_split, problem_dir
from objrec.interface import Prediction, Recognizer, get_recognizer
from objrec.yolo.realtime import CONDITIONS, Detector, detections, open_camera

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SUIT_NAMES = {
    "H": "Hearts",
    "D": "Diamonds",
    "C": "Clubs",
    "S": "Spades",
}


def format_label(problem: Problem, label: str | None) -> tuple[str, str]:
    """Return (primary_text, subtitle_text) for the prediction readout."""
    if label is None:
        return "No Detection", "Object could not be detected"
    if problem == "rps":
        return label.capitalize(), f"Class: {label}"
    suit = label[-1]
    rank = label[:-1]
    if suit in SUIT_NAMES:
        return label, f"{rank} of {SUIT_NAMES[suit]}"
    return label, f"Class: {label}"


def cv_to_qpixmap(img: np.ndarray) -> QPixmap:
    """Convert an OpenCV BGR or grayscale uint8 image to a safe QPixmap."""
    if img.ndim == 2:
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    else:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def default_browse_dir(problem: Problem) -> str:
    """Start the file dialog directly inside the active problem's dataset folder."""
    try:
        return str(problem_dir(problem))
    except FileNotFoundError:
        return str(DATA_DIR) if DATA_DIR.is_dir() else ""


# ---------------------------------------------------------------------------
# Stylesheet (Clean Neutral Dark)
# ---------------------------------------------------------------------------

DARK_QSS = """
QMainWindow, QWidget {
    background-color: #111317;
    color: #E4E6EB;
    font-family: "Segoe UI", sans-serif;
    font-size: 13px;
}
QLabel {
    background-color: transparent;
}
QFrame#HeaderBar {
    background-color: #16191F;
    border-bottom: 1px solid #262A33;
}
QLabel#AppTitle {
    font-size: 16px;
    font-weight: 600;
    color: #F3F4F6;
}
QLabel#AppSubtitle {
    font-size: 12px;
    color: #8A919E;
}
QFrame#Card {
    background-color: #181B22;
    border: 1px solid #262A33;
    border-radius: 10px;
}
QLabel#SectionTitle {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.6px;
    color: #8A919E;
    text-transform: uppercase;
}
QFrame#DropZone {
    background-color: #13161C;
    border: 1.5px dashed #343A46;
    border-radius: 8px;
}
QFrame#DropZone:hover {
    border-color: #3B82F6;
    background-color: #181D27;
}
QPushButton {
    background-color: #20242D;
    color: #E4E6EB;
    border: 1px solid #2E3440;
    border-radius: 7px;
    padding: 7px 12px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #282D38;
    border-color: #3F4756;
}
QPushButton:disabled {
    background-color: #181B22;
    color: #565D6B;
    border-color: #232730;
}
QPushButton#PillBtn {
    background-color: #14171D;
    color: #9AA1AE;
    border: 1px solid #2A2F3A;
    border-radius: 7px;
    padding: 8px 6px;
    font-weight: 500;
}
QPushButton#PillBtn:checked {
    background-color: #2563EB;
    color: #FFFFFF;
    border-color: #3B82F6;
    font-weight: 600;
}
QPushButton#PillBtn:hover:!checked {
    background-color: #1E222B;
    color: #E4E6EB;
}
QPushButton#PrimaryBtn {
    background-color: #2563EB;
    color: #FFFFFF;
    border: none;
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 13px;
    font-weight: 600;
}
QPushButton#PrimaryBtn:hover {
    background-color: #3B82F6;
}
QPushButton#PrimaryBtn:disabled {
    background-color: #232834;
    color: #5E6675;
}
QPushButton#SecondaryBtn {
    background-color: #1B2230;
    color: #93C5FD;
    border: 1px solid #2B3B55;
    border-radius: 8px;
    padding: 8px 12px;
    font-weight: 500;
}
QPushButton#SecondaryBtn:hover {
    background-color: #222D40;
    border-color: #3B82F6;
}
QPushButton#SecondaryBtn:disabled {
    background-color: #181B22;
    color: #565D6B;
    border-color: #232730;
}
QPushButton#StepThumb {
    background-color: #13161C;
    border: 1.5px solid #262A33;
    border-radius: 8px;
    padding: 5px;
    color: #B4BAC6;
    font-size: 11px;
}
QPushButton#StepThumb:checked {
    border-color: #3B82F6;
    background-color: #1B2333;
    color: #FFFFFF;
}
QPushButton#StepThumb:hover:!checked {
    border-color: #3F4756;
}
QLabel#ResultLabel {
    font-size: 26px;
    font-weight: 700;
    color: #F3F4F6;
}
QLabel#ResultLabelMiss {
    font-size: 20px;
    font-weight: 600;
    color: #F87171;
}
QLabel#MetricPill {
    background-color: #20242D;
    border: 1px solid #2E3440;
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 12px;
    font-weight: 500;
    color: #C7CCD6;
}
QLabel#Muted {
    color: #8A919E;
    font-size: 12px;
}
QProgressBar {
    background-color: #232730;
    border: none;
    border-radius: 4px;
    height: 8px;
}
QProgressBar::chunk {
    background-color: #3B82F6;
    border-radius: 4px;
}
QTabWidget::pane {
    border: 1px solid #262A33;
    border-radius: 10px;
    background-color: #181B22;
    top: -1px;
}
QTabBar::tab {
    background-color: #13161C;
    color: #8A919E;
    border: 1px solid #262A33;
    border-bottom: none;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    padding: 8px 16px;
    margin-right: 4px;
    font-weight: 500;
}
QTabBar::tab:selected {
    background-color: #181B22;
    color: #F3F4F6;
    border-color: #3B82F6;
    font-weight: 600;
}
QScrollArea {
    border: none;
    background-color: transparent;
}
QComboBox, QLineEdit, QSpinBox {
    background-color: #14171D;
    color: #E4E6EB;
    border: 1px solid #2A2F3A;
    border-radius: 7px;
    padding: 6px 10px;
}
QComboBox:focus, QLineEdit:focus, QSpinBox:focus {
    border-color: #3B82F6;
}
QComboBox QAbstractItemView {
    background-color: #181B22;
    color: #E4E6EB;
    border: 1px solid #2E3440;
    selection-background-color: #2563EB;
}
QPushButton#DangerBtn {
    background-color: #DC2626;
    color: #FFFFFF;
    border: none;
    border-radius: 7px;
    padding: 7px 12px;
    font-weight: 600;
}
QPushButton#DangerBtn:hover {
    background-color: #EF4444;
}
"""


# ---------------------------------------------------------------------------
# Custom Widgets
# ---------------------------------------------------------------------------

class ImageCanvas(QLabel):
    """Aspect-ratio-preserving image viewer with smooth scaling."""

    def __init__(self, placeholder: str = "No image loaded") -> None:
        super().__init__(placeholder)
        self._pixmap: QPixmap | None = None
        self._placeholder = placeholder
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(220, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("color: #6B7280; font-size: 12px;")

    def set_cv_image(self, img: np.ndarray | None) -> None:
        if img is None:
            self._pixmap = None
            self.setPixmap(QPixmap())
            self.setText(self._placeholder)
            return
        self._pixmap = cv_to_qpixmap(img)
        self._render()

    def _render(self) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        scaled = self._pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._render()


class DropZone(QFrame):
    """Drag-and-drop image picker area."""

    file_dropped = Signal(str)
    clicked = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("DropZone")
        self.setAcceptDrops(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 18, 14, 18)
        lay.setSpacing(4)

        title = QLabel("Drop an image here")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-weight: 600; font-size: 13px; background: transparent; border: none;")

        sub = QLabel("or click to browse (.jpg, .png, .webp)")
        sub.setObjectName("Muted")
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setStyleSheet("background: transparent; border: none;")

        lay.addWidget(title)
        lay.addWidget(sub)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if Path(url.toLocalFile()).suffix.lower() in IMAGE_EXTS:
                    event.acceptProposedAction()
                    return

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            p = url.toLocalFile()
            if Path(p).suffix.lower() in IMAGE_EXTS:
                self.file_dropped.emit(p)
                return


# ---------------------------------------------------------------------------
# Background Worker
# ---------------------------------------------------------------------------

class InferenceWorker(QThread):
    finished_single = Signal(str, str, dict)
    finished_compare = Signal(str, dict, dict)
    failed = Signal(str)

    def __init__(
        self,
        cache: dict[tuple[Problem, Method], Recognizer],
        problem: Problem,
        method: Method | None,
        img_bgr: np.ndarray,
        compare: bool = False,
    ) -> None:
        super().__init__()
        self.cache = cache
        self.problem = problem
        self.method = method
        self.img_bgr = img_bgr
        self.compare = compare

    def _get(self, problem: Problem, method: Method) -> Recognizer:
        key = (problem, method)
        if key not in self.cache:
            rec = get_recognizer(problem, method)
            rec.load()
            self.cache[key] = rec
        return self.cache[key]

    def run(self) -> None:
        try:
            if self.compare:
                c_rec = self._get(self.problem, "classical")
                y_rec = self._get(self.problem, "yolo")
                c_out = c_rec.predict(self.img_bgr, with_steps=True)
                y_out = y_rec.predict(self.img_bgr, with_steps=True)
                self.finished_compare.emit(self.problem, c_out, y_out)
            else:
                assert self.method is not None
                rec = self._get(self.problem, self.method)
                out = rec.predict(self.img_bgr, with_steps=True)
                self.finished_single.emit(self.problem, self.method, out)
        except Exception as exc:
            self.failed.emit(str(exc))


class RealtimeWorker(QThread):
    """Background webcam capture + YOLO inference loop using objrec.yolo.realtime."""

    frame_ready = Signal(object, dict)
    detector_loaded = Signal(object)
    status_changed = Signal(str)
    recording_changed = Signal(bool)
    failed = Signal(str)

    def __init__(
        self,
        detector: Detector | None,
        mode: str,
        camera: int,
        condition: str,
        expected: str | None,
        out_dir: Path | None = None,
        width: int = 1280,
        height: int = 720,
    ) -> None:
        super().__init__()
        self._detector = detector
        self._mode: str = mode  # "auto", "rps", or "cards"
        self._camera = camera
        self._condition = condition
        self._expected = expected
        self._out_dir = out_dir or (OUTPUTS_DIR / "realtime")
        self._width = width
        self._height = height

        self._lock = threading.Lock()
        self._running = True
        self._snapshot_requested = False
        self._toggle_rec_requested = False

    def set_mode(self, mode: str) -> None:
        with self._lock:
            self._mode = mode

    def set_condition(self, condition: str) -> None:
        with self._lock:
            self._condition = condition

    def set_expected(self, expected: str | None) -> None:
        with self._lock:
            self._expected = expected or None

    def request_snapshot(self) -> None:
        with self._lock:
            self._snapshot_requested = True

    def request_toggle_recording(self) -> None:
        with self._lock:
            self._toggle_rec_requested = True

    def stop(self) -> None:
        with self._lock:
            self._running = False

    def run(self) -> None:
        cap: cv2.VideoCapture | None = None
        writer: cv2.VideoWriter | None = None
        clip_path: Path | None = None
        active_mode: str | None = None
        last_auto_problem: Problem = "cards"
        frame_times: deque[float] = deque(maxlen=30)

        try:
            if self._detector is None:
                self.status_changed.emit("Loading YOLO models...")
                self._detector = Detector()
                self.detector_loaded.emit(self._detector)

            with self._lock:
                if not self._running:
                    return

            self.status_changed.emit(f"Opening camera {self._camera}...")
            cap = open_camera(self._camera, self._width, self._height)
            self.status_changed.emit("Live")

            while True:
                with self._lock:
                    if not self._running:
                        break
                    mode = self._mode
                    condition = self._condition
                    expected = self._expected
                    take_snap = self._snapshot_requested
                    self._snapshot_requested = False
                    toggle_rec = self._toggle_rec_requested
                    self._toggle_rec_requested = False

                if active_mode is not None and mode != active_mode and writer is not None:
                    writer.release()
                    writer = None
                    self.recording_changed.emit(False)
                    self.status_changed.emit(f"Saved clip -> {clip_path.name if clip_path else ''}")
                active_mode = mode

                ok, frame = cap.read()
                if not ok:
                    self.failed.emit("Camera frame grab failed.")
                    break

                t_frame = time.perf_counter()
                if mode == "auto":
                    res_r, ms_r = self._detector("rps", frame)
                    res_c, ms_c = self._detector("cards", frame)
                    dets_r = detections(res_r)
                    dets_c = detections(res_c)
                    infer_ms = ms_r + ms_c
                    conf_r = dets_r[0]["conf"] if dets_r else -1.0
                    conf_c = dets_c[0]["conf"] if dets_c else -1.0
                    if conf_r >= conf_c and conf_r >= 0.0:
                        problem: Problem = "rps"
                        res, dets = res_r, dets_r
                        last_auto_problem = "rps"
                        annotated = res.plot()
                    elif conf_c >= 0.0:
                        problem = "cards"
                        res, dets = res_c, dets_c
                        last_auto_problem = "cards"
                        annotated = res.plot()
                    else:
                        problem = last_auto_problem
                        dets = []
                        annotated = frame.copy()
                else:
                    problem = mode  # type: ignore[assignment]
                    res, infer_ms = self._detector(problem, frame)
                    annotated = res.plot()
                    dets = detections(res)
                frame_times.append(t_frame)
                fps = (
                    (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])
                    if len(frame_times) > 1 and frame_times[-1] > frame_times[0]
                    else 0.0
                )

                if toggle_rec:
                    if writer is None:
                        d = self._out_dir / problem / condition
                        d.mkdir(parents=True, exist_ok=True)
                        clip_path = d / f"{datetime.now():%Y%m%d_%H%M%S}.mp4"
                        h, w = annotated.shape[:2]
                        writer = cv2.VideoWriter(
                            str(clip_path),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            max(5.0, round(fps) or 10),
                            (w, h),
                        )
                        self.recording_changed.emit(True)
                        self.status_changed.emit(f"Recording -> {clip_path.name}")
                    else:
                        writer.release()
                        writer = None
                        self.recording_changed.emit(False)
                        self.status_changed.emit(f"Saved clip -> {clip_path.name if clip_path else ''}")

                if writer is not None:
                    writer.write(annotated)

                if take_snap:
                    d = self._out_dir / problem / condition
                    d.mkdir(parents=True, exist_ok=True)
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                    cv2.imwrite(str(d / f"{stamp}_raw.jpg"), frame)
                    cv2.imwrite(str(d / f"{stamp}_det.jpg"), annotated)
                    rec = {
                        "time": stamp,
                        "problem": problem,
                        "condition": condition,
                        "inference_ms": round(infer_ms, 1),
                        "fps": round(fps, 1),
                        "detections": dets,
                        "expected": expected,
                        "note": "",
                    }
                    self._out_dir.mkdir(parents=True, exist_ok=True)
                    with open(self._out_dir / "log.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    self.status_changed.emit(f"Snapshot -> {problem}/{condition}/{stamp}")

                self.frame_ready.emit(
                    annotated,
                    {
                        "problem": problem,
                        "dets": dets,
                        "infer_ms": infer_ms,
                        "fps": fps,
                        "condition": condition,
                        "expected": expected,
                        "recording": writer is not None,
                    },
                )
        except SystemExit as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            if writer is not None:
                writer.release()
                self.recording_changed.emit(False)
            if cap is not None:
                cap.release()


# ---------------------------------------------------------------------------
# Main Window
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("IF4073 - Object Recognition")
        self.resize(1260, 800)
        self.setMinimumSize(1000, 660)

        self._problem: Problem = "cards"
        self._method: Method = "classical"
        self._img_bgr: np.ndarray | None = None
        self._img_path: Path | None = None
        self._cache: dict[tuple[Problem, Method], Recognizer] = {}
        self._worker: InferenceWorker | None = None
        self._rt_detector: Detector | None = None
        self._rt_worker: RealtimeWorker | None = None
        self._rt_mode: str = "auto"
        self._current_steps: dict[str, np.ndarray] = {}
        self._last_compare: tuple[str, dict[Method, Prediction]] | None = None

        self._build_ui()
        self.setStyleSheet(DARK_QSS)

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Header bar
        header = QFrame()
        header.setObjectName("HeaderBar")
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(20, 12, 20, 12)

        title_box = QVBoxLayout()
        title_box.setSpacing(1)
        t_lbl = QLabel("IF4073 - Object Recognition")
        t_lbl.setObjectName("AppTitle")
        s_lbl = QLabel("Rock-Paper-Scissors & Playing Cards · Classical CV and YOLO")
        s_lbl.setObjectName("AppSubtitle")
        title_box.addWidget(t_lbl)
        title_box.addWidget(s_lbl)
        h_lay.addLayout(title_box)
        h_lay.addStretch()

        self.status_pill = QLabel("Ready")
        self.status_pill.setObjectName("MetricPill")
        h_lay.addWidget(self.status_pill)
        outer.addWidget(header)

        # Body: Left sidebar + Right workspace
        body = QHBoxLayout()
        body.setContentsMargins(16, 16, 16, 16)
        body.setSpacing(16)
        outer.addLayout(body, stretch=1)

        body.addWidget(self._build_sidebar())
        body.addWidget(self._build_workspace(), stretch=1)

    def _card_frame(self, title: str) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setObjectName("Card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 14)
        lay.setSpacing(10)
        lbl = QLabel(title)
        lbl.setObjectName("SectionTitle")
        lay.addWidget(lbl)
        return card, lay

    def _build_sidebar(self) -> QWidget:
        side = QWidget()
        side.setFixedWidth(316)
        lay = QVBoxLayout(side)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        # 1. Input Image Card
        c_in, l_in = self._card_frame("Input Image")
        self.input_card = c_in
        self.drop_zone = DropZone()
        self.drop_zone.file_dropped.connect(self.load_image)
        self.drop_zone.clicked.connect(self._browse_file)
        l_in.addWidget(self.drop_zone)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.browse_btn = QPushButton("Open File")
        self.browse_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.browse_btn.clicked.connect(self._browse_file)
        self.sample_btn = QPushButton("Random Sample")
        self.sample_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.sample_btn.setToolTip("Load a random image from the dataset validation split")
        self.sample_btn.clicked.connect(self._load_random_sample)
        btn_row.addWidget(self.browse_btn)
        btn_row.addWidget(self.sample_btn)
        l_in.addLayout(btn_row)

        self.file_info_lbl = QLabel("No image selected")
        self.file_info_lbl.setObjectName("Muted")
        self.file_info_lbl.setWordWrap(True)
        l_in.addWidget(self.file_info_lbl)
        lay.addWidget(c_in)

        # 2. Problem & Method Card
        c_cfg, l_cfg = self._card_frame("Configuration")
        self.config_card = c_cfg

        self.prob_group = QButtonGroup(self)
        p_row = QHBoxLayout()
        p_row.setSpacing(8)
        self.btn_rps = QPushButton("RPS (3)")
        self.btn_cards = QPushButton("Cards (52)")
        for b, key in ((self.btn_rps, "rps"), (self.btn_cards, "cards")):
            b.setObjectName("PillBtn")
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _chk, k=key: self._set_problem(k))
            self.prob_group.addButton(b)
            p_row.addWidget(b)
        self.btn_cards.setChecked(True)
        l_cfg.addLayout(p_row)

        self.meth_group = QButtonGroup(self)
        m_row = QHBoxLayout()
        m_row.setSpacing(8)
        self.btn_classical = QPushButton("Classical")
        self.btn_yolo = QPushButton("YOLO")
        for b, key in ((self.btn_classical, "classical"), (self.btn_yolo, "yolo")):
            b.setObjectName("PillBtn")
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _chk, k=key: self._set_method(k))
            self.meth_group.addButton(b)
            m_row.addWidget(b)
        self.btn_classical.setChecked(True)
        l_cfg.addLayout(m_row)

        self.run_btn = QPushButton("Run Recognition")
        self.run_btn.setObjectName("PrimaryBtn")
        self.run_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.run_btn.setEnabled(False)
        self.run_btn.clicked.connect(self._run_single)
        l_cfg.addWidget(self.run_btn)

        self.compare_btn = QPushButton("Compare Classical vs YOLO")
        self.compare_btn.setObjectName("SecondaryBtn")
        self.compare_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.compare_btn.setEnabled(False)
        self.compare_btn.clicked.connect(self._run_compare)
        l_cfg.addWidget(self.compare_btn)
        lay.addWidget(c_cfg)

        # 3. Prediction Result Card
        c_res, l_res = self._card_frame("Result")
        self.res_main_lbl = QLabel("-")
        self.res_main_lbl.setObjectName("ResultLabel")
        self.res_sub_lbl = QLabel("Load an image and click Run")
        self.res_sub_lbl.setObjectName("Muted")
        l_res.addWidget(self.res_main_lbl)
        l_res.addWidget(self.res_sub_lbl)

        conf_row = QHBoxLayout()
        conf_lbl = QLabel("Confidence")
        conf_lbl.setObjectName("Muted")
        self.conf_val_lbl = QLabel("0.0%")
        self.conf_val_lbl.setStyleSheet("font-weight: 600;")
        conf_row.addWidget(conf_lbl)
        conf_row.addStretch()
        conf_row.addWidget(self.conf_val_lbl)
        l_res.addLayout(conf_row)

        self.conf_bar = QProgressBar()
        self.conf_bar.setRange(0, 1000)
        self.conf_bar.setValue(0)
        self.conf_bar.setTextVisible(False)
        l_res.addWidget(self.conf_bar)

        meta_row = QHBoxLayout()
        self.time_pill = QLabel("Time: -")
        self.time_pill.setObjectName("MetricPill")
        self.method_pill = QLabel("Method: -")
        self.method_pill.setObjectName("MetricPill")
        meta_row.addWidget(self.time_pill)
        meta_row.addWidget(self.method_pill)
        l_res.addLayout(meta_row)

        lay.addWidget(c_res)
        lay.addStretch()
        return side

    def _build_workspace(self) -> QWidget:
        self.tabs = QTabWidget()

        # --- Tab 1: Visual Inspection & Steps ---
        tab1 = QWidget()
        t1_lay = QVBoxLayout(tab1)
        t1_lay.setContentsMargins(14, 14, 14, 14)
        t1_lay.setSpacing(12)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(8)

        # Left pane: Input image
        in_card, in_lay = self._card_frame("Input")
        self.input_canvas = ImageCanvas("Drop or open an image to begin")
        in_lay.addWidget(self.input_canvas, stretch=1)
        splitter.addWidget(in_card)

        # Right pane: Selected step / output image
        out_card, out_lay = self._card_frame("Output")
        self.step_title_lbl = out_card.findChild(QLabel, "SectionTitle")
        self.output_canvas = ImageCanvas("Run recognition to view output and steps")
        out_lay.addWidget(self.output_canvas, stretch=1)
        splitter.addWidget(out_card)
        splitter.setSizes([440, 440])
        t1_lay.addWidget(splitter, stretch=1)

        # Bottom filmstrip: Intermediate Processing Steps
        steps_card, steps_lay = self._card_frame("Intermediate Steps")
        steps_card.setFixedHeight(178)
        self.steps_scroll = QScrollArea()
        self.steps_scroll.setWidgetResizable(True)
        self.steps_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.steps_container = QWidget()
        self.steps_row = QHBoxLayout(self.steps_container)
        self.steps_row.setContentsMargins(2, 2, 2, 2)
        self.steps_row.setSpacing(10)
        self.steps_row.addStretch()
        self.steps_scroll.setWidget(self.steps_container)
        steps_lay.addWidget(self.steps_scroll)
        t1_lay.addWidget(steps_card)

        self.tabs.addTab(tab1, "Inspection")

        # --- Tab 2: Side-by-Side Comparison ---
        tab2 = QWidget()
        t2_lay = QHBoxLayout(tab2)
        t2_lay.setContentsMargins(14, 14, 14, 14)
        t2_lay.setSpacing(14)

        self.cmp_widgets: dict[Method, dict] = {}
        for m_key, title in (("classical", "Classical"), ("yolo", "YOLO")):
            card, clay = self._card_frame(title)
            canvas = ImageCanvas(f"Click 'Compare Classical vs YOLO' to view {title}")
            clay.addWidget(canvas, stretch=1)

            lbl = QLabel("-")
            lbl.setObjectName("ResultLabel")
            sub = QLabel("Waiting for comparison")
            sub.setObjectName("Muted")
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setValue(0)
            bar.setTextVisible(False)
            pill = QLabel("Time: -   |   Conf: -")
            pill.setObjectName("MetricPill")

            clay.addWidget(lbl)
            clay.addWidget(sub)
            clay.addWidget(bar)
            clay.addWidget(pill)
            t2_lay.addWidget(card, stretch=1)
            self.cmp_widgets[m_key] = {"canvas": canvas, "lbl": lbl, "sub": sub, "bar": bar, "pill": pill}

        self.tabs.addTab(tab2, "Classical vs YOLO")

        # --- Tab 3: Live Camera (YOLO) ---
        tab3 = QWidget()
        t3_lay = QVBoxLayout(tab3)
        t3_lay.setContentsMargins(14, 14, 14, 14)
        t3_lay.setSpacing(12)

        ctrl_card = QFrame()
        ctrl_card.setObjectName("Card")
        ctrl_vlay = QVBoxLayout(ctrl_card)
        ctrl_vlay.setContentsMargins(12, 10, 12, 10)
        ctrl_vlay.setSpacing(8)

        # Row 1: Camera start/stop + Auto / RPS / Cards mode + Snapshot & Record
        row1 = QHBoxLayout()
        row1.setSpacing(8)

        self.rt_toggle_btn = QPushButton("Start Camera")
        self.rt_toggle_btn.setObjectName("PrimaryBtn")
        self.rt_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.rt_toggle_btn.clicked.connect(self._toggle_realtime)
        row1.addWidget(self.rt_toggle_btn)

        self.rt_mode_group = QButtonGroup(self)
        self.rt_mode_btns: dict[str, QPushButton] = {}
        for m_key, m_label in (("auto", "Auto (Both)"), ("rps", "RPS (3)"), ("cards", "Cards (52)")):
            b = QPushButton(m_label)
            b.setObjectName("PillBtn")
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setMinimumWidth(84)
            b.clicked.connect(lambda _chk, k=m_key: self._set_rt_mode(k))
            self.rt_mode_group.addButton(b)
            self.rt_mode_btns[m_key] = b
            row1.addWidget(b)
        self.rt_mode_btns["auto"].setChecked(True)

        row1.addStretch()

        cam_lbl = QLabel("Cam")
        cam_lbl.setObjectName("Muted")
        self.rt_cam_spin = QSpinBox()
        self.rt_cam_spin.setRange(0, 9)
        self.rt_cam_spin.setValue(0)
        self.rt_cam_spin.setFixedWidth(54)
        row1.addWidget(cam_lbl)
        row1.addWidget(self.rt_cam_spin)

        self.rt_snap_btn = QPushButton("Snapshot")
        self.rt_snap_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.rt_snap_btn.setEnabled(False)
        self.rt_snap_btn.clicked.connect(self._on_rt_snapshot)
        row1.addWidget(self.rt_snap_btn)

        self.rt_rec_btn = QPushButton("Record")
        self.rt_rec_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.rt_rec_btn.setEnabled(False)
        self.rt_rec_btn.clicked.connect(self._on_rt_record_toggle)
        row1.addWidget(self.rt_rec_btn)
        ctrl_vlay.addLayout(row1)

        # Row 2: Optional condition tag & expected label for self-test logging
        row2 = QHBoxLayout()
        row2.setSpacing(8)
        cond_lbl = QLabel("Condition")
        cond_lbl.setObjectName("Muted")
        self.rt_cond_combo = QComboBox()
        self.rt_cond_combo.addItems(CONDITIONS)
        self.rt_cond_combo.currentTextChanged.connect(self._on_rt_condition_changed)
        row2.addWidget(cond_lbl)
        row2.addWidget(self.rt_cond_combo)

        self.rt_expected_edit = QLineEdit()
        self.rt_expected_edit.setPlaceholderText("Optional expected label for OK/WRONG check (e.g. 7H, rock)")
        self.rt_expected_edit.setClearButtonEnabled(True)
        self.rt_expected_edit.textChanged.connect(self._on_rt_expected_changed)
        row2.addWidget(self.rt_expected_edit, stretch=1)
        ctrl_vlay.addLayout(row2)

        t3_lay.addWidget(ctrl_card)

        vid_card, vid_lay = self._card_frame("Live Webcam Feed (YOLO)")
        self.rt_canvas = ImageCanvas("Click 'Start Camera' — Auto mode detects both RPS and Playing Cards")
        vid_lay.addWidget(self.rt_canvas, stretch=1)

        info_row = QHBoxLayout()
        info_row.setSpacing(8)
        self.rt_fps_pill = QLabel("FPS: -")
        self.rt_fps_pill.setObjectName("MetricPill")
        self.rt_infer_pill = QLabel("Inference: -")
        self.rt_infer_pill.setObjectName("MetricPill")
        self.rt_boxes_pill = QLabel("Boxes: 0")
        self.rt_boxes_pill.setObjectName("MetricPill")
        self.rt_expected_pill = QLabel("Expected: -")
        self.rt_expected_pill.setObjectName("MetricPill")
        self.rt_msg_lbl = QLabel("Ready · Auto mode detects RPS & Cards automatically")
        self.rt_msg_lbl.setObjectName("Muted")
        info_row.addWidget(self.rt_fps_pill)
        info_row.addWidget(self.rt_infer_pill)
        info_row.addWidget(self.rt_boxes_pill)
        info_row.addWidget(self.rt_expected_pill)
        info_row.addStretch()
        info_row.addWidget(self.rt_msg_lbl)
        vid_lay.addLayout(info_row)

        t3_lay.addWidget(vid_card, stretch=1)

        self.tabs.addTab(tab3, "Live Camera (YOLO)")
        self.tabs.currentChanged.connect(self._on_tab_changed)
        return self.tabs

    def _on_tab_changed(self, index: int) -> None:
        is_live = index == 2
        self.input_card.setVisible(not is_live)
        self.config_card.setVisible(not is_live)

    # ------------------------------------------------------------------ Actions
    def _set_problem(self, problem: Problem) -> None:
        self._problem = problem

    def _set_rt_mode(self, mode: str) -> None:
        self._rt_mode = mode
        if self._rt_worker is not None and self._rt_worker.isRunning():
            self._rt_worker.set_mode(mode)
            if mode != "auto":
                self.rt_expected_edit.clear()

    def _set_method(self, method: Method) -> None:
        self._method = method
        if self._last_compare is not None:
            cmp_problem, cmp_outputs = self._last_compare
            if cmp_problem == self._problem and method in cmp_outputs:
                self._update_result_card(cmp_problem, method, cmp_outputs[method])

    def _browse_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Input Image",
            default_browse_dir(self._problem),
            "Images (*.jpg *.jpeg *.png *.bmp *.webp)",
        )
        if path:
            self.load_image(path)

    def _load_random_sample(self) -> None:
        try:
            samples = load_split(self._problem, "valid")
            sample = random.choice(samples)
            self.load_image(str(sample.path))
        except Exception as exc:
            QMessageBox.warning(self, "Dataset Not Found", f"Could not load a sample image:\n{exc}")

    def load_image(self, path_str: str) -> None:
        try:
            img = imread(path_str)
        except Exception as exc:
            QMessageBox.critical(self, "Failed to Open Image", str(exc))
            return
        self._img_bgr = img
        self._img_path = Path(path_str)
        h, w = img.shape[:2]
        self.file_info_lbl.setText(f"{self._img_path.name} ({w} x {h} px)")
        self.input_canvas.set_cv_image(img)
        self._reset_results()
        self.run_btn.setEnabled(True)
        self.compare_btn.setEnabled(True)
        self.status_pill.setText("Image loaded")

    def _reset_results(self) -> None:
        self._last_compare = None
        self.res_main_lbl.setText("-")
        self.res_main_lbl.setObjectName("ResultLabel")
        self.res_main_lbl.style().unpolish(self.res_main_lbl)
        self.res_main_lbl.style().polish(self.res_main_lbl)
        self.res_sub_lbl.setText("Click Run Recognition or Compare")
        self.conf_val_lbl.setText("0.0%")
        self.conf_bar.setValue(0)
        self.time_pill.setText("Time: -")
        self.method_pill.setText("Method: -")

        self._current_steps = {}
        while self.steps_row.count():
            item = self.steps_row.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self.steps_row.addStretch()
        self.output_canvas.set_cv_image(None)
        if self.step_title_lbl is not None:
            self.step_title_lbl.setText("Output")

        for w in self.cmp_widgets.values():
            w["canvas"].set_cv_image(None)
            w["lbl"].setText("-")
            w["lbl"].setObjectName("ResultLabel")
            w["lbl"].style().unpolish(w["lbl"])
            w["lbl"].style().polish(w["lbl"])
            w["sub"].setText("Waiting for comparison")
            w["bar"].setValue(0)
            w["pill"].setText("Time: -   |   Conf: -")

    def _set_busy(self, busy: bool, msg: str) -> None:
        self.run_btn.setEnabled(not busy and self._img_bgr is not None)
        self.compare_btn.setEnabled(not busy and self._img_bgr is not None)
        self.status_pill.setText(msg)

    def _run_single(self) -> None:
        if self._img_bgr is None:
            return
        self._set_busy(True, f"Running {self._problem.upper()} ({self._method})...")
        self._worker = InferenceWorker(self._cache, self._problem, self._method, self._img_bgr, compare=False)
        self._worker.finished_single.connect(self._on_single_done)
        self._worker.failed.connect(self._on_error)
        self._worker.start()

    def _run_compare(self) -> None:
        if self._img_bgr is None:
            return
        self.tabs.setCurrentIndex(1)
        self._set_busy(True, f"Comparing Classical vs YOLO ({self._problem.upper()})...")
        self._worker = InferenceWorker(self._cache, self._problem, None, self._img_bgr, compare=True)
        self._worker.finished_compare.connect(self._on_compare_done)
        self._worker.failed.connect(self._on_error)
        self._worker.start()

    def _on_error(self, err: str) -> None:
        self._set_busy(False, "Error")
        QMessageBox.critical(self, "Inference Error", err)

    def _update_result_card(self, problem: str, method: str, out: Prediction) -> None:
        primary, sub = format_label(problem, out["label"])  # type: ignore[arg-type]
        self.res_main_lbl.setText(primary)
        self.res_main_lbl.setObjectName("ResultLabel" if out["label"] is not None else "ResultLabelMiss")
        self.res_main_lbl.style().unpolish(self.res_main_lbl)
        self.res_main_lbl.style().polish(self.res_main_lbl)
        self.res_sub_lbl.setText(sub)

        conf_pct = max(0.0, min(100.0, out["conf"] * 100.0))
        self.conf_val_lbl.setText(f"{conf_pct:.1f}%")
        self.conf_bar.setValue(int(round(conf_pct * 10)))
        self.time_pill.setText(f"{out['time_ms']:.2f} ms")
        self.method_pill.setText(f"{problem.upper()} · {method.capitalize()}")

        self._populate_steps(out["steps"])

    def _on_single_done(self, problem: str, method: str, out: Prediction) -> None:
        self._set_busy(False, "Done")
        self.tabs.setCurrentIndex(0)
        self._update_result_card(problem, method, out)

    def _populate_steps(self, steps: dict[str, np.ndarray]) -> None:
        while self.steps_row.count():
            item = self.steps_row.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()

        self._current_steps = steps
        if not steps:
            self.output_canvas.set_cv_image(self._img_bgr)
            self.steps_row.addStretch()
            return

        group = QButtonGroup(self)
        last_btn: QPushButton | None = None
        last_name = ""

        for name, img in steps.items():
            btn = QPushButton()
            btn.setObjectName("StepThumb")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFixedSize(134, 114)

            bl = QVBoxLayout(btn)
            bl.setContentsMargins(4, 4, 4, 4)
            bl.setSpacing(4)
            thumb = QLabel()
            thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
            thumb.setStyleSheet("background: transparent; border: none;")
            pm = cv_to_qpixmap(img).scaled(
                QSize(118, 76),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            thumb.setPixmap(pm)

            short = name if len(name) <= 19 else name[:17] + "..."
            cap = QLabel(short)
            cap.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cap.setToolTip(name)
            cap.setStyleSheet("font-size: 11px; background: transparent; border: none;")
            bl.addWidget(thumb)
            bl.addWidget(cap)

            btn.clicked.connect(lambda _chk, n=name: self._show_step(n))
            group.addButton(btn)
            self.steps_row.addWidget(btn)
            last_btn = btn
            last_name = name

        self.steps_row.addStretch()
        if last_btn is not None:
            last_btn.setChecked(True)
            self._show_step(last_name)

    def _show_step(self, name: str) -> None:
        img = self._current_steps.get(name)
        if img is not None:
            self.output_canvas.set_cv_image(img)
            if self.step_title_lbl is not None:
                self.step_title_lbl.setText(name.upper())

    def _on_compare_done(self, problem: str, c_out: Prediction, y_out: Prediction) -> None:
        self._set_busy(False, "Done")
        outputs: dict[Method, Prediction] = {"classical": c_out, "yolo": y_out}
        self._last_compare = (problem, outputs)
        for m_key, out in outputs.items():
            w = self.cmp_widgets[m_key]
            vis = list(out["steps"].values())[-1] if out["steps"] else self._img_bgr
            w["canvas"].set_cv_image(vis)
            primary, sub = format_label(problem, out["label"])  # type: ignore[arg-type]
            w["lbl"].setText(primary)
            w["lbl"].setObjectName("ResultLabel" if out["label"] is not None else "ResultLabelMiss")
            w["lbl"].style().unpolish(w["lbl"])
            w["lbl"].style().polish(w["lbl"])
            w["sub"].setText(sub)
            conf_pct = max(0.0, min(100.0, out["conf"] * 100.0))
            w["bar"].setValue(int(round(conf_pct * 10)))
            w["pill"].setText(f"{out['time_ms']:.2f} ms   |   Conf: {conf_pct:.1f}%")

        self._update_result_card(problem, self._method, outputs[self._method])

    # ------------------------------------------------------------------ Live Camera (YOLO)
    def _toggle_realtime(self) -> None:
        if self._rt_worker is not None and self._rt_worker.isRunning():
            self._stop_realtime()
        else:
            self._start_realtime()

    def _start_realtime(self) -> None:
        self.tabs.setCurrentIndex(2)
        self.rt_toggle_btn.setText("Stop Camera")
        self.rt_toggle_btn.setObjectName("DangerBtn")
        self.rt_toggle_btn.style().unpolish(self.rt_toggle_btn)
        self.rt_toggle_btn.style().polish(self.rt_toggle_btn)
        self.rt_cam_spin.setEnabled(False)
        self.rt_snap_btn.setEnabled(False)
        self.rt_rec_btn.setEnabled(False)
        self.status_pill.setText("Starting camera...")
        self.rt_msg_lbl.setText("Initializing...")

        worker = RealtimeWorker(
            detector=self._rt_detector,
            mode=self._rt_mode,
            camera=self.rt_cam_spin.value(),
            condition=self.rt_cond_combo.currentText(),
            expected=self.rt_expected_edit.text().strip() or None,
        )
        worker.detector_loaded.connect(self._on_rt_detector_loaded)
        worker.frame_ready.connect(self._on_rt_frame)
        worker.status_changed.connect(self._on_rt_status)
        worker.recording_changed.connect(self._on_rt_recording_changed)
        worker.failed.connect(self._on_rt_error)
        worker.finished.connect(self._on_rt_finished)
        self._rt_worker = worker
        worker.start()

    def _stop_realtime(self) -> None:
        if self._rt_worker is not None and self._rt_worker.isRunning():
            self.rt_msg_lbl.setText("Stopping camera...")
            self._rt_worker.stop()
            self._rt_worker.wait(3000)

    def _on_rt_detector_loaded(self, detector: Detector) -> None:
        self._rt_detector = detector

    def _on_rt_condition_changed(self, condition: str) -> None:
        if self._rt_worker is not None and self._rt_worker.isRunning():
            self._rt_worker.set_condition(condition)

    def _on_rt_expected_changed(self, text: str) -> None:
        cleaned = text.strip() or None
        if self._rt_worker is not None and self._rt_worker.isRunning():
            self._rt_worker.set_expected(cleaned)
        if cleaned is None:
            self.rt_expected_pill.setText("Expected: -")

    def _on_rt_snapshot(self) -> None:
        if self._rt_worker is not None and self._rt_worker.isRunning():
            self._rt_worker.request_snapshot()

    def _on_rt_record_toggle(self) -> None:
        if self._rt_worker is not None and self._rt_worker.isRunning():
            self._rt_worker.request_toggle_recording()

    def _on_rt_recording_changed(self, recording: bool) -> None:
        self.rt_rec_btn.setText("Stop Rec" if recording else "Record")
        self.rt_rec_btn.setObjectName("DangerBtn" if recording else "")
        self.rt_rec_btn.style().unpolish(self.rt_rec_btn)
        self.rt_rec_btn.style().polish(self.rt_rec_btn)

    def _on_rt_status(self, msg: str) -> None:
        self.rt_msg_lbl.setText(msg)
        self.status_pill.setText(msg if len(msg) <= 28 else "Live")
        if msg == "Live":
            self.rt_snap_btn.setEnabled(True)
            self.rt_rec_btn.setEnabled(True)

    def _on_rt_error(self, err: str) -> None:
        self.rt_msg_lbl.setText(f"Error: {err}")
        self.status_pill.setText("Camera Error")
        QMessageBox.warning(self, "Live Camera Error", err)

    def _on_rt_finished(self) -> None:
        self.rt_toggle_btn.setText("Start Camera")
        self.rt_toggle_btn.setObjectName("PrimaryBtn")
        self.rt_toggle_btn.style().unpolish(self.rt_toggle_btn)
        self.rt_toggle_btn.style().polish(self.rt_toggle_btn)
        self.rt_cam_spin.setEnabled(True)
        self.rt_snap_btn.setEnabled(False)
        self.rt_rec_btn.setEnabled(False)
        self._on_rt_recording_changed(False)
        self.rt_canvas.set_cv_image(None)
        self.rt_fps_pill.setText("FPS: -")
        self.rt_infer_pill.setText("Inference: -")
        self.rt_boxes_pill.setText("Boxes: 0")
        self.rt_expected_pill.setText("Expected: -")
        if self.status_pill.text() != "Camera Error":
            self.status_pill.setText("Ready")
            self.rt_msg_lbl.setText("Camera stopped")
        self._rt_worker = None

    def _on_rt_frame(self, annotated: np.ndarray, meta: dict) -> None:
        if self._rt_worker is None or not self._rt_worker.isRunning():
            return
        self.rt_canvas.set_cv_image(annotated)
        dets: list[dict] = meta["dets"]
        problem: Problem = meta["problem"]
        infer_ms: float = meta["infer_ms"]
        fps: float = meta["fps"]
        expected: str | None = meta["expected"]

        self.rt_fps_pill.setText(f"FPS: {fps:.1f}")
        self.rt_infer_pill.setText(f"Inference: {infer_ms:.0f} ms")
        self.rt_boxes_pill.setText(f"Boxes: {len(dets)}")

        if expected:
            ok = bool(dets) and dets[0]["label"].lower() == expected.lower()
            self.rt_expected_pill.setText(f"Expected: {expected} ({'OK' if ok else 'WRONG'})")
        else:
            self.rt_expected_pill.setText("Expected: -")

        # Keep the left-sidebar Result card in sync only while viewing the Live tab
        if self.tabs.currentIndex() != 2:
            return
        top_label = dets[0]["label"] if dets else None
        top_conf = float(dets[0]["conf"]) if dets else 0.0
        primary, sub = format_label(problem, top_label)
        self.res_main_lbl.setText(primary)
        self.res_main_lbl.setObjectName("ResultLabel" if top_label is not None else "ResultLabelMiss")
        self.res_main_lbl.style().unpolish(self.res_main_lbl)
        self.res_main_lbl.style().polish(self.res_main_lbl)
        self.res_sub_lbl.setText(sub)
        conf_pct = max(0.0, min(100.0, top_conf * 100.0))
        self.conf_val_lbl.setText(f"{conf_pct:.1f}%")
        self.conf_bar.setValue(int(round(conf_pct * 10)))
        self.time_pill.setText(f"{infer_ms:.1f} ms")
        suffix = " (Auto)" if self._rt_mode == "auto" else ""
        self.method_pill.setText(f"{problem.upper()} · Live YOLO{suffix}")

    def closeEvent(self, event) -> None:
        self._stop_realtime()
        super().closeEvent(event)


def main() -> None:
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
