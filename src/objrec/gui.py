"""Desktop GUI for Tugas 4 IF4073 Object Recognition (PySide6).

Integrates all 4 combinations:
  - Rock-Paper-Scissors (Classical & YOLO)
  - Playing Cards 52-class (Classical & YOLO)

Launch with:
    uv run objrec-gui
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QSize, Qt, QThread, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from objrec.config import DATA_DIR, IMAGE_EXTS, Method, Problem
from objrec.data import imread, load_split, problem_dir
from objrec.interface import Prediction, Recognizer, get_recognizer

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
        self._current_steps: dict[str, np.ndarray] = {}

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
        return self.tabs

    # ------------------------------------------------------------------ Actions
    def _set_problem(self, problem: Problem) -> None:
        self._problem = problem

    def _set_method(self, method: Method) -> None:
        self._method = method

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
        self.run_btn.setEnabled(True)
        self.compare_btn.setEnabled(True)
        self.status_pill.setText("Image loaded")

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

    def _on_single_done(self, problem: str, method: str, out: Prediction) -> None:
        self._set_busy(False, "Done")
        self.tabs.setCurrentIndex(0)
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
        for m_key, out in (("classical", c_out), ("yolo", y_out)):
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


def main() -> None:
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
