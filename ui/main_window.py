import logging
from pathlib import Path

import cv2
import numpy as np

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QStatusBar, QLabel, QPushButton, QMessageBox, QProgressDialog,
    QSlider, QSizePolicy, QScrollArea, QFrame,
    QAbstractButton, QAbstractSlider,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QAction, QKeySequence, QShortcut

from ui.image_canvas import ImageCanvas, TOOL_NONE, TOOL_SAM_POS, TOOL_MEASURE
from ui.film_strip import FilmStripWidget
from ui.control_panel import ControlPanel
from ui.stats_panel import StatsPanel
from ui.batch_dialog import BatchDialog
from ui.training_dialog import TrainingDialog
from ui.auto_process_dialog import AutoProcessDialog
from core.measurements import (
    ImageState, compute_measurements, render_annotation, auto_classify_mortality,
    SCALE_RING, SCALE_LINE,
)
from core.scale_detector import detect_scale_circle
from core.coral_segmenter import CoralSegmenter
from core.experiment_trainer import ExperimentTrainer
from core.session_store import (
    save_session, load_session, save_batch_settings, save_cover_config,
)
from core import cover as cover_engine
from core.cover import (
    DEFAULT_COVER_CONFIG, AOI_CIRCLE, AOI_RING_TO_CORAL, zoom_level_to_frac,
)
from core.point_classifier import PointClassifier, LOW_CONFIDENCE
from utils.csv_writer import CSVWriter, CoverCSVWriter
from ui.image_canvas import TOOL_COVER

logger = logging.getLogger(__name__)


class SAMImageWorker(QThread):
    done = pyqtSignal(bool)

    def __init__(self, segmenter, image_rgb):
        super().__init__()
        self.segmenter = segmenter
        self.image_rgb = image_rgb

    def run(self):
        ok = self.segmenter.set_image(self.image_rgb)
        self.done.emit(ok)


class SAMPredictWorker(QThread):
    result = pyqtSignal(object)  # np.ndarray | None

    def __init__(self, segmenter, points, labels):
        super().__init__()
        self.segmenter = segmenter
        self.points = points
        self.labels = labels

    def run(self):
        mask = self.segmenter.predict(self.points, self.labels)
        self.result.emit(mask)


class SAMDownloadWorker(QThread):
    progress = pyqtSignal(int, int)   # downloaded, total
    done = pyqtSignal(object)         # Path or None

    def run(self):
        from utils.sam_downloader import ensure_sam_weights
        try:
            path = ensure_sam_weights(
                progress_callback=lambda d, t: self.progress.emit(d, t)
            )
            self.done.emit(path)
        except Exception as exc:
            logger.error("SAM download failed: %s", exc)
            self.done.emit(None)


class _CoverTrainWorker(QThread):
    progress = pyqtSignal(int, int)   # images featurised, total
    done     = pyqtSignal(bool)       # training succeeded

    def __init__(self, classifier, samples, labels):
        super().__init__()
        self._clf = classifier
        self._samples = samples
        self._labels = labels

    def run(self):
        try:
            ok = self._clf.train(
                self._samples, self._labels,
                progress_cb=lambda d, t: self.progress.emit(d, t),
            )
        except Exception as exc:
            logger.error("Cover classifier training failed: %s", exc)
            ok = False
        self.done.emit(bool(ok))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Coral Image Analyzer")
        self.setMinimumSize(1400, 800)

        self.states: list[ImageState] = []
        self.current_index = 0
        self.output_dir: Path | None = None
        self.csv_writer: CSVWriter | None = None
        self.cover_csv: CoverCSVWriter | None = None
        self.cover_config: dict = {k: (list(v) if isinstance(v, list) else v)
                                   for k, v in DEFAULT_COVER_CONFIG.items()}
        self.segmenter: CoralSegmenter | None = None

        self._sam_image_worker: SAMImageWorker | None = None
        self._sam_predict_worker: SAMPredictWorker | None = None
        self._sam_download_worker: SAMDownloadWorker | None = None
        self._sam_rerun_pending = False   # a new point arrived while SAM was running

        # Strong references to every running QThread. A worker stays here until
        # its `finished` signal fires, so it is never garbage-collected (and thus
        # never destroyed by Qt) while still running — which would abort the app.
        self._active_workers: set = set()

        # Undo stack — list of state snapshots for the current image
        self._undo_stack: list[dict] = []
        self._redo_stack: list[dict] = []

        # Per-experiment ML models
        self.trainer = ExperimentTrainer()
        self._retrain_worker: QThread | None = None
        self.point_clf = PointClassifier()
        self._cover_retrain_worker: QThread | None = None
        self._cover_stale = False   # cover points out of date vs an edited coral mask

        self._setup_ui()
        self._setup_menu()
        self._setup_shortcuts()
        self._init_sam()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)

        # Fixed-proportion horizontal split (70 % canvas / 30 % controls).
        # A plain QHBoxLayout with stretch factors keeps proportions locked as
        # the window resizes — no draggable splitter handle.
        cols = QHBoxLayout()
        cols.setContentsMargins(0, 0, 0, 0)
        cols.setSpacing(4)

        # ── Left side: canvas + zoom bar + film strip ─────────────────
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(2)

        self.canvas = ImageCanvas()
        self.canvas.scale_changed.connect(self._on_scale_changed)
        self.canvas.scale_line_changed.connect(self._on_scale_line_changed)
        self.canvas.mask_changed.connect(self._on_mask_changed)
        self.canvas.painting_started.connect(self._push_undo)
        self.canvas.handle_drag_started.connect(self._push_undo)
        self.canvas.sam_point_added.connect(self._on_sam_point_added)
        self.canvas.zoom_changed.connect(self._on_canvas_zoom_changed)
        self.canvas.tool_requested.connect(self._activate_tool)
        left_layout.addWidget(self.canvas)

        left_layout.addWidget(self._build_zoom_bar())

        # Film strip sits below the zoom bar, aligned with the canvas
        self.film_strip = FilmStripWidget()
        self.film_strip.image_selected.connect(self._navigate_to)
        left_layout.addWidget(self.film_strip)

        cols.addWidget(left, 80)

        # ── Right side: scrollable control panel + fixed stats ───────────
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(4)

        self.control_panel = ControlPanel()
        self.control_panel.tool_changed.connect(self.canvas.set_tool)
        self.control_panel.brush_size_changed.connect(self.canvas.set_brush_size)
        self.canvas.brush_size_changed.connect(self.control_panel.set_brush_slider)
        self.control_panel.run_detect_scale_requested.connect(self._detect_scale)
        self.control_panel.clear_points_requested.connect(self._clear_sam_points)
        self.control_panel.clear_mask_requested.connect(self._clear_mask)
        self.control_panel.sat_threshold_changed.connect(self._recompute_mortality)
        self.control_panel.val_threshold_changed.connect(self._recompute_mortality)
        self.control_panel.mortality_edit_started.connect(self._push_undo)
        self.control_panel.train_requested.connect(self._train_and_autoprocess)
        self.control_panel.all_dead_requested.connect(self._fill_all_dead)
        self.control_panel.all_alive_requested.connect(self._fill_all_alive)
        self.control_panel.cover_generate_requested.connect(self._generate_cover_points)
        self.control_panel.cover_draw_aoi_requested.connect(self._begin_cover_aoi_draw)
        self.control_panel.cover_label_selected.connect(self._on_cover_label_selected)
        self.control_panel.cover_train_requested.connect(self._train_cover_classifier)
        self.control_panel.cover_autoclassify_requested.connect(self._autoclassify_cover)
        self.control_panel.cover_zoom_changed.connect(self._on_cover_zoom_changed)
        self.canvas.cover_changed.connect(self._on_cover_changed)
        self.canvas.cover_aoi_changed.connect(self._on_cover_aoi_changed)
        self.canvas.cover_focus_changed.connect(self._on_cover_focus_changed)

        # Wrap in a scroll area so the controls never get squished.
        # SetMinimumSize on the panel's layout ensures the scrollbar appears
        # instead of content collapsing (important on macOS).
        ctrl_scroll = QScrollArea()
        ctrl_scroll.setWidget(self.control_panel)
        ctrl_scroll.setWidgetResizable(True)
        ctrl_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        ctrl_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        ctrl_scroll.setFrameShape(QFrame.Shape.NoFrame)
        ctrl_scroll.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        right_layout.addWidget(ctrl_scroll)

        self.stats_panel = StatsPanel()
        self.stats_panel.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed
        )
        right_layout.addWidget(self.stats_panel)

        # Approve & Save — pinned below the measurements panel so it is always
        # visible no matter how far the control panel above is scrolled.
        self._approve_btn = QPushButton("✓  Approve & Save   [⌘↵]")
        self._approve_btn.setMinimumHeight(40)
        self._approve_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._approve_btn.setStyleSheet(
            "QPushButton { background: #2a7a2a; color: white; font-weight: bold;"
            " border-radius: 4px; }"
            "QPushButton:hover { background: #3a9a3a; }"
        )
        self._approve_btn.setToolTip("Approve this image and save its measurements  (⌘ Return)")
        self._approve_btn.clicked.connect(self._approve_current)
        right_layout.addWidget(self._approve_btn)

        cols.addWidget(right, 20)
        root.addLayout(cols)

        self._status = QStatusBar()
        self.setStatusBar(self._status)
        self._status.showMessage("Ready — open a batch to begin  (File → Open Batch)")

    def _build_zoom_bar(self) -> QWidget:
        bar = QWidget()
        bar.setFixedHeight(32)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(4, 0, 4, 0)
        layout.setSpacing(4)

        fit_btn = QPushButton("Fit")
        fit_btn.setFixedWidth(36)
        fit_btn.setToolTip("Reset to fit-to-view")
        fit_btn.clicked.connect(self.canvas.fit_view)
        layout.addWidget(fit_btn)

        zoom_out_btn = QPushButton("−")
        zoom_out_btn.setFixedWidth(28)
        zoom_out_btn.clicked.connect(lambda: self.canvas.set_zoom(self.canvas.get_zoom() / 1.25))
        layout.addWidget(zoom_out_btn)

        self._zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self._zoom_slider.setRange(10, 800)   # 10 % – 800 % of fit scale
        self._zoom_slider.setValue(100)
        self._zoom_slider.setToolTip("Zoom level (% of fit-to-view)")
        self._zoom_slider.valueChanged.connect(self._on_zoom_slider_changed)
        layout.addWidget(self._zoom_slider)

        zoom_in_btn = QPushButton("+")
        zoom_in_btn.setFixedWidth(28)
        zoom_in_btn.clicked.connect(lambda: self.canvas.set_zoom(self.canvas.get_zoom() * 1.25))
        layout.addWidget(zoom_in_btn)

        self._zoom_label = QLabel("100%")
        self._zoom_label.setFixedWidth(48)
        self._zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._zoom_label)

        layout.addSpacing(8)

        self._overlay_btn = QPushButton("Hide Overlay")
        self._overlay_btn.setCheckable(True)
        self._overlay_btn.setMinimumWidth(110)
        self._overlay_btn.setToolTip("Show or hide the green/red tissue overlay")
        self._overlay_btn.toggled.connect(self._on_overlay_toggled)
        layout.addWidget(self._overlay_btn)

        self._autozoom_btn = QPushButton("Auto-zoom to Scale")
        self._autozoom_btn.setCheckable(True)
        self._autozoom_btn.setMinimumWidth(150)
        self._autozoom_btn.setToolTip(
            "When on, the view zooms to fit the scale (with a margin)\n"
            "each time you move a scale handle."
        )
        self._autozoom_btn.toggled.connect(self.canvas.set_auto_zoom_scale)
        self._autozoom_btn.setChecked(True)   # enabled by default
        layout.addWidget(self._autozoom_btn)

        # Gear button reveals a hidden slider for the auto-zoom margin
        self._buffer_btn = QPushButton("⚙")
        self._buffer_btn.setCheckable(True)
        self._buffer_btn.setFixedWidth(28)
        self._buffer_btn.setToolTip("Adjust the auto-zoom margin around the scale")
        self._buffer_btn.toggled.connect(self._on_buffer_toggle)
        layout.addWidget(self._buffer_btn)

        self._buffer_slider = QSlider(Qt.Orientation.Horizontal)
        self._buffer_slider.setRange(0, 50)
        self._buffer_slider.setValue(10)        # 10% margin by default
        self._buffer_slider.setFixedWidth(80)
        self._buffer_slider.setToolTip("Margin around the scale when auto-zooming")
        self._buffer_slider.valueChanged.connect(self._on_buffer_changed)
        self._buffer_slider.setVisible(False)
        layout.addWidget(self._buffer_slider)

        self._buffer_label = QLabel("10%")
        self._buffer_label.setFixedWidth(34)
        self._buffer_label.setVisible(False)
        layout.addWidget(self._buffer_label)

        # Prevent any zoom-bar control from stealing keyboard focus from the canvas
        for w in bar.findChildren(QAbstractButton):
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for w in bar.findChildren(QAbstractSlider):
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        return bar

    def _on_overlay_toggled(self, hidden: bool):
        self.canvas.set_overlay_visible(not hidden)
        self._overlay_btn.setText("Show Overlay" if hidden else "Hide Overlay")

    def _on_buffer_toggle(self, shown: bool):
        self._buffer_slider.setVisible(shown)
        self._buffer_label.setVisible(shown)

    def _on_buffer_changed(self, value: int):
        self._buffer_label.setText(f"{value}%")
        self.canvas.set_autozoom_buffer(value / 100.0)

    def _on_canvas_zoom_changed(self, pct: float):
        """Canvas emitted a new zoom level — update the bar without feedback loop."""
        self._zoom_slider.blockSignals(True)
        self._zoom_slider.setValue(int(round(pct)))
        self._zoom_slider.blockSignals(False)
        self._zoom_label.setText(f"{int(round(pct))}%")

    def _on_zoom_slider_changed(self, value: int):
        self.canvas.set_zoom(float(value))

    def _setup_menu(self):
        mb = self.menuBar()

        file_menu = mb.addMenu("File")

        open_act = QAction("Open Batch…", self)
        open_act.setShortcut("Ctrl+O")
        open_act.triggered.connect(self._open_batch)
        file_menu.addAction(open_act)

        file_menu.addSeparator()

        quit_act = QAction("Quit", self)
        quit_act.setShortcut("Ctrl+Q")
        quit_act.triggered.connect(self.close)
        file_menu.addAction(quit_act)

        help_menu = mb.addMenu("Help")
        about_act = QAction("About", self)
        about_act.triggered.connect(self._show_about)
        help_menu.addAction(about_act)

    # ------------------------------------------------------------------
    # SAM initialisation
    # ------------------------------------------------------------------

    def _init_sam(self):
        from utils.sam_downloader import _weights_dir, SAM_FILENAME
        weights = _weights_dir() / SAM_FILENAME

        if weights.exists() and weights.stat().st_size > 10_000_000:
            self._load_sam_model(weights)
        else:
            answer = QMessageBox.question(
                self,
                "Download SAM model",
                "The Segment Anything Model (SAM) weights (~375 MB) are not present.\n"
                "Download now? (Required for automatic coral segmentation.)\n\n"
                "You can still use the brush tools without SAM.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if answer == QMessageBox.StandardButton.Yes:
                self._download_sam()
            else:
                self._status.showMessage("SAM not available — brush tools only.")

    def _download_sam(self):
        self._progress_dlg = QProgressDialog("Downloading SAM weights…", "Cancel", 0, 100, self)
        self._progress_dlg.setWindowModality(Qt.WindowModality.WindowModal)
        self._progress_dlg.show()

        self._sam_download_worker = SAMDownloadWorker()
        self._sam_download_worker.progress.connect(self._on_download_progress)
        self._sam_download_worker.done.connect(self._on_download_done)
        self._track_worker(self._sam_download_worker)
        self._sam_download_worker.start()

    def _on_download_progress(self, downloaded: int, total: int):
        if total > 0:
            self._progress_dlg.setValue(int(downloaded / total * 100))

    def _on_download_done(self, path):
        self._progress_dlg.close()
        if path:
            self._load_sam_model(path)
        else:
            QMessageBox.warning(self, "Download failed",
                "Could not download SAM weights. Check your internet connection.\n"
                "Brush tools are still available.")
            self._status.showMessage("SAM unavailable — brush tools only.")

    def _load_sam_model(self, weights_path: Path):
        self.segmenter = CoralSegmenter(weights_path)
        if self.segmenter.load_model():
            self._status.showMessage("SAM loaded. Open a batch to begin.")
        else:
            self.segmenter = None
            self._status.showMessage("SAM failed to load — brush tools only.")

    # ------------------------------------------------------------------
    # Batch loading
    # ------------------------------------------------------------------

    def _open_batch(self):
        dlg = BatchDialog(self)
        if not dlg.exec():
            return

        paths, diameter_mm, output_dir, scale_type, cover_config = dlg.get_result()
        if not paths:
            return

        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.csv_writer = CSVWriter(self.output_dir / "measurements.csv")

        # Remember the chosen scale settings so a future reopen can pre-fill them
        save_batch_settings(self.output_dir, scale_type, diameter_mm)

        # Cover configuration comes from the batch dialog (enable, AOI, points,
        # layout); persist it for next time and apply it to the UI.
        self.cover_config = cover_config
        save_cover_config(self.output_dir, self.cover_config)
        self.control_panel.set_cover_config(self.cover_config)
        self.canvas.set_cover_labels(self.cover_config["labels"])
        self.canvas.set_cover_zoom_frac(
            zoom_level_to_frac(self.cover_config.get("zoom_level", 4))
        )
        if self.cover_config.get("enabled"):
            label_names = [l["name"] for l in self.cover_config["labels"]]
            self.cover_csv = CoverCSVWriter(self.output_dir / "cover.csv", label_names)
        else:
            self.cover_csv = None

        # Point classifier: reset, then load a saved one for this batch if present
        self.point_clf.reset()
        clf_path = self.output_dir / "imagek_pointclf.pth"
        if clf_path.exists():
            self.point_clf.load(clf_path)
        self.control_panel.set_cover_classifier_ready(self.point_clf.is_trained)

        # Reset ML model for the new batch, then try to load a saved one
        self.trainer.reset()
        model_path = self.output_dir / "imagek_model.pth"
        if model_path.exists():
            ok = self.trainer.load(model_path)
            if ok:
                self._status.showMessage("Loaded saved ML model for this batch.")
            else:
                self._status.showMessage(
                    "Saved model is from an older version and was skipped — retrain to rebuild it."
                )

        self.states = []
        for p in paths:
            img = cv2.imread(str(p))
            if img is not None:
                self.states.append(ImageState(
                    image_path=p,
                    image_bgr=img,
                    scale_diameter_mm=diameter_mm,
                    scale_type=scale_type,
                ))

        if not self.states:
            QMessageBox.warning(self, "No images", "No readable images found in the selected folder.")
            return

        # Restore any previously saved annotation state for this batch
        n_restored = load_session(self.states, self.output_dir)
        if n_restored:
            self._status.showMessage(
                f"Restored {n_restored} previously annotated image(s)."
            )

        self.film_strip.load_batch(self.states)
        self.current_index = 0
        self._load_current()
        self._update_nav()
        self._update_ml_status()

    # ------------------------------------------------------------------
    # Per-image loading
    # ------------------------------------------------------------------

    def _load_current(self):
        if not self.states:
            return
        state = self.states[self.current_index]

        # Clear undo/redo history whenever we move to a different image
        self._undo_stack.clear()
        self._redo_stack.clear()

        self.canvas.load_image(state.image_bgr)
        self.canvas.set_scale_mode(state.scale_type)
        self.control_panel.set_scale_type(state.scale_type)

        prev = self.states[self.current_index - 1] if self.current_index > 0 else None
        if state.scale_type == SCALE_LINE:
            # Restore saved line, or inherit from previous image, or keep default
            if state.scale_x2 != state.scale_x1 or state.scale_y2 != state.scale_y1:
                self.canvas.set_scale_line(state.scale_x1, state.scale_y1,
                                           state.scale_x2, state.scale_y2)
            elif prev is not None and (prev.scale_x2 != prev.scale_x1 or prev.scale_y2 != prev.scale_y1):
                state.scale_x1, state.scale_y1 = prev.scale_x1, prev.scale_y1
                state.scale_x2, state.scale_y2 = prev.scale_x2, prev.scale_y2
                self.canvas.set_scale_line(state.scale_x1, state.scale_y1,
                                           state.scale_x2, state.scale_y2)
                self._status.showMessage("Scale bar copied from previous image — adjust if needed.")
            else:
                # Adopt the canvas's default line endpoints into the state
                x1, y1, x2, y2 = self.canvas.get_scale_line()
                state.scale_x1, state.scale_y1, state.scale_x2, state.scale_y2 = x1, y1, x2, y2
                self._status.showMessage("Place the scale bar endpoints on the ruler.")
        else:
            # Ring: restore saved, or inherit from previous image, or auto-detect
            if state.scale_radius > 0:
                self.canvas.set_scale_circle(state.scale_cx, state.scale_cy, state.scale_radius)
            elif prev is not None and prev.scale_radius > 0:
                self.canvas.set_scale_circle(prev.scale_cx, prev.scale_cy, prev.scale_radius)
                state.scale_cx, state.scale_cy, state.scale_radius = (
                    prev.scale_cx, prev.scale_cy, prev.scale_radius
                )
                self._status.showMessage("Scale ring copied from previous image — adjust if needed.")
            else:
                self._detect_scale(save_undo=False)

        self._refresh_px_per_mm()

        # Restore masks
        if state.mask_footprint is not None:
            dead = state.mask_dead if state.mask_dead is not None else np.zeros_like(state.mask_footprint)
            self.canvas.set_mask(state.mask_footprint, dead)

        # Restore SAM points
        self.canvas.clear_sam_points()
        for x, y, lbl in state.sam_points:
            self.canvas.add_sam_point_visual(x, y, lbl)

        # Restore benthic-cover points + AOI
        self._cover_stale = False
        self.canvas.set_cover_aoi(state.cover_aoi)
        self.canvas.set_cover_points(state.cover_points)
        self._update_cover_summary()

        self.control_panel.set_notes(state.notes)
        # Default to "add coral point" so the user can click immediately
        self._activate_tool(TOOL_SAM_POS)
        self._update_stats()

        # Pre-compute SAM embeddings in background
        if self.segmenter and self.segmenter.ready:
            # If a previous image's embedding is still computing (fast scrolling),
            # stop listening to it so it can't post a stale "SAM ready" message.
            # It stays referenced in _active_workers and is cleaned up on finish.
            if self._sam_image_worker is not None:
                try:
                    self._sam_image_worker.done.disconnect(self._on_sam_image_ready)
                except TypeError:
                    pass
            image_rgb = cv2.cvtColor(state.image_bgr, cv2.COLOR_BGR2RGB)
            self._status.showMessage("Computing SAM embeddings for this image…")
            self._sam_image_worker = SAMImageWorker(self.segmenter, image_rgb)
            self._sam_image_worker.done.connect(self._on_sam_image_ready)
            self._track_worker(self._sam_image_worker)
            self._sam_image_worker.start()
        else:
            self._status.showMessage(f"Image {self.current_index + 1}/{len(self.states)}: {state.image_path.name}")

    def _on_sam_image_ready(self, ok: bool):
        if ok:
            state = self._current_state()
            name = state.image_path.name if state else ""
            self._status.showMessage(f"SAM ready — {name}")
        else:
            self._status.showMessage("SAM embedding failed for this image.")

    # ------------------------------------------------------------------
    # Scale detection
    # ------------------------------------------------------------------

    def _refresh_px_per_mm(self):
        """Recompute the scale factor and push it to the canvas (for the ruler tool)."""
        state = self._current_state()
        if state is None:
            return
        from core.measurements import scale_px_per_mm
        self.canvas.set_px_per_mm(scale_px_per_mm(state))

    def _detect_scale(self, *, save_undo: bool = True):
        state = self._current_state()
        if state is None:
            return
        if state.scale_type == SCALE_LINE:
            self._status.showMessage("Auto-detect is only available for ring scales.")
            return
        if save_undo:
            self._push_undo()
        result = detect_scale_circle(state.image_bgr)
        h, w = state.image_bgr.shape[:2]
        if result:
            cx, cy, r = result
            self._status.showMessage("Scale ring detected — adjust handles if needed.")
        else:
            cx, cy = w / 2.0, h / 2.0
            r = min(w, h) * 0.30
            self._status.showMessage("Could not detect scale ring — please adjust the circle manually.")
        self.canvas.set_scale_circle(cx, cy, r)
        state.scale_cx, state.scale_cy, state.scale_radius = cx, cy, r
        self._update_stats()

    # ------------------------------------------------------------------
    # SAM segmentation
    # ------------------------------------------------------------------

    def _run_sam(self):
        state = self._current_state()
        if state is None:
            return
        if self.segmenter is None or not self.segmenter.ready:
            QMessageBox.information(
                self, "SAM not available",
                "SAM is not loaded. Use the brush tools to outline the coral manually."
            )
            return

        points = [(x, y) for x, y, _ in state.sam_points]
        labels = [lbl for _, _, lbl in state.sam_points]

        # Default: use scale ring center as positive prompt if no points set
        if not points and state.scale_radius > 0:
            points = [(int(state.scale_cx), int(state.scale_cy))]
            labels = [1]
        if not points:
            self._status.showMessage("Add at least one point, or detect the scale ring first.")
            return

        self._status.showMessage("Running SAM…")
        self.control_panel.set_sam_running(True)
        self._sam_predict_worker = SAMPredictWorker(self.segmenter, points, labels)
        self._sam_predict_worker.result.connect(self._on_sam_result)
        self._track_worker(self._sam_predict_worker)
        self._sam_predict_worker.start()

    def _on_sam_result(self, mask):
        self.control_panel.set_sam_running(False)
        state = self._current_state()
        if state is None:
            return

        if mask is not None:
            self._push_undo()
            state.mask_footprint = mask
            state.mask_dead = auto_classify_mortality(
                mask, state.image_bgr,
                self.control_panel.sat_threshold,
                self.control_panel.val_threshold,
            )
            dead = state.mask_dead if state.mask_dead is not None else np.zeros_like(mask, dtype=bool)
            self.canvas.set_mask(mask, dead)
            self._update_stats()
            self._status.showMessage("SAM updated — add more points or adjust with brush tools.")
        else:
            self._status.showMessage("SAM failed — try a different point or use the brush tools.")

        # A new point arrived while this run was in flight — run again now.
        if self._sam_rerun_pending:
            self._sam_rerun_pending = False
            self._run_sam_auto()

    # ------------------------------------------------------------------
    # Canvas signal handlers
    # ------------------------------------------------------------------

    def _on_scale_changed(self, cx: float, cy: float, r: float):
        state = self._current_state()
        if state:
            state.scale_cx, state.scale_cy, state.scale_radius = cx, cy, r
            self._refresh_px_per_mm()
            self._update_stats()

    def _on_scale_line_changed(self, x1: float, y1: float, x2: float, y2: float):
        state = self._current_state()
        if state:
            state.scale_x1, state.scale_y1 = x1, y1
            state.scale_x2, state.scale_y2 = x2, y2
            self._refresh_px_per_mm()
            self._update_stats()

    def _on_mask_changed(self):
        state = self._current_state()
        if state:
            fp, dead = self.canvas.get_mask()
            state.mask_footprint = fp
            state.mask_dead = dead
            self._update_stats()

            # If cover points were placed around the coral (ring-to-coral AOI),
            # editing the mask makes them stale — warn until they're regenerated.
            if (self.cover_config.get("enabled")
                    and self.cover_config.get("aoi_mode") == AOI_RING_TO_CORAL
                    and state.cover_points and not self._cover_stale):
                self._cover_stale = True
                self._status.showMessage(
                    "⚠ Coral mask changed — regenerate cover points so they stay "
                    "outside the new coral outline."
                )
                self._update_cover_summary()

    def _on_sam_point_added(self, x: int, y: int, label: int):
        self._push_undo()
        state = self._current_state()
        if state:
            state.sam_points.append((x, y, label))
        self._run_sam_auto()

    def _run_sam_auto(self):
        """Run SAM immediately after a point is placed.
        If a prediction is already in flight, queue one re-run for when it finishes."""
        if self._sam_predict_worker and self._sam_predict_worker.isRunning():
            self._sam_rerun_pending = True
            return
        self._run_sam()

    def _clear_sam_points(self):
        self._push_undo()
        state = self._current_state()
        if state:
            state.sam_points.clear()
        self.canvas.clear_sam_points()

    def _clear_mask(self):
        self._push_undo()
        state = self._current_state()
        if state:
            state.mask_footprint = None
            state.mask_dead = None
        self.canvas.clear_mask()
        self._update_stats()

    def _recompute_mortality(self):
        state = self._current_state()
        if state is None or state.mask_footprint is None:
            return
        state.mask_dead = auto_classify_mortality(
            state.mask_footprint, state.image_bgr,
            self.control_panel.sat_threshold,
            self.control_panel.val_threshold,
        )
        dead = state.mask_dead if state.mask_dead is not None else np.zeros_like(state.mask_footprint, dtype=bool)
        self.canvas.set_mask(state.mask_footprint, dead)
        self._update_stats()

    def _fill_all_dead(self):
        state = self._current_state()
        if state is None or state.mask_footprint is None:
            return
        self._push_undo()
        state.mask_dead = state.mask_footprint.copy()
        self.canvas.set_mask(state.mask_footprint, state.mask_dead)
        self._update_stats()

    def _fill_all_alive(self):
        state = self._current_state()
        if state is None or state.mask_footprint is None:
            return
        self._push_undo()
        state.mask_dead = np.zeros_like(state.mask_footprint, dtype=bool)
        self.canvas.set_mask(state.mask_footprint, state.mask_dead)
        self._update_stats()

    # ------------------------------------------------------------------
    # Benthic cover
    # ------------------------------------------------------------------

    def _generate_cover_points(self):
        state = self._current_state()
        if state is None:
            return
        n = int(self.cover_config.get("n_points", 50))
        layout = self.cover_config.get("layout")
        aoi_mode = self.cover_config.get("aoi_mode")

        # The "inside ring, outside coral" AOI depends on both the scale ring
        # and the coral mask; without them, points would silently land on the
        # coral (or the whole image). Require them before generating.
        if aoi_mode == AOI_RING_TO_CORAL:
            if state.scale_type != SCALE_RING or state.scale_radius <= 0:
                QMessageBox.information(
                    self, "Scale ring needed",
                    "The “inside ring, outside coral” area needs a scale ring.\n"
                    "Set the scale ring first, or choose a different area in batch settings.",
                )
                return
            if state.mask_footprint is None or not state.mask_footprint.any():
                QMessageBox.information(
                    self, "Coral mask needed first",
                    "This area is the band between the scale ring and the coral, so the "
                    "coral mask must exist before points are placed.\n\n"
                    "Draw the coral mask (Step 2) first, then generate cover points.",
                )
                return

        aoi = cover_engine.compute_aoi(state, aoi_mode)
        if not aoi.any():
            QMessageBox.information(
                self, "No area of interest",
                "The selected area is empty. For a rectangle or circle, click "
                "\"Draw AOI on image\" and drag out the region first.",
            )
            return

        state.cover_points = cover_engine.generate_points(aoi, n, layout)
        self._cover_stale = False
        self.canvas.set_cover_points(state.cover_points)
        self._update_cover_summary()
        if state.cover_points:
            # Guided classification: zoom in on the first point; classifying it
            # (via the class palette) auto-advances to the next.
            self.canvas.set_tool(TOOL_COVER)
            self.canvas.focus_cover_point(0)
        else:
            self._status.showMessage("No points placed.")

    def _begin_cover_aoi_draw(self):
        mode = self.cover_config.get("aoi_mode")
        shape = "circle" if mode == AOI_CIRCLE else "rect"
        self.canvas.begin_aoi_draw(shape)
        self._status.showMessage(f"Drag on the image to draw the {shape} area of interest.")

    def _on_cover_zoom_changed(self, level: int):
        self.cover_config["zoom_level"] = int(level)
        self.canvas.set_cover_zoom_frac(zoom_level_to_frac(level))
        if self.output_dir:
            save_cover_config(self.output_dir, self.cover_config)

    def _on_cover_aoi_changed(self, shape):
        state = self._current_state()
        if state:
            state.cover_aoi = shape

    def _on_cover_label_selected(self, name: str):
        # Classify the focused point and auto-advance to the next one
        self.canvas.classify_current(name)

    def _on_cover_focus_changed(self, idx: int, total: int):
        if idx < 0:
            # Sequence finished — zoom back out to the whole frame
            self.canvas.fit_view()
            self._status.showMessage(f"All {total} cover points classified.")
        else:
            self._status.showMessage(
                f"Cover point {idx + 1} / {total} — click its class to label and advance."
            )

    def _on_cover_changed(self):
        state = self._current_state()
        if state:
            state.cover_points = self.canvas.get_cover_points()
            self._update_cover_summary()

    def _update_cover_summary(self):
        state = self._current_state()
        if state is None:
            return
        names = [l["name"] for l in self.cover_config["labels"]]
        counts, classified, total, percents = cover_engine.cover_stats(
            state.cover_points, names
        )
        if total == 0:
            self.control_panel.update_cover_summary("No points yet.")
            return
        top = sorted(
            ((percents[n], n) for n in names if counts[n] > 0), reverse=True
        )[:4]
        lines = [f"{classified}/{total} points classified"]
        lines += [f"• {name}: {pct:.0f}%" for pct, name in top]
        if self._cover_stale:
            lines.append("⚠ Mask changed — regenerate points")
        self.control_panel.update_cover_summary("\n".join(lines))

    def _train_cover_classifier(self):
        # Gather every image's confirmed (labelled) cover points as training data
        samples = [(s.image_bgr, [p for p in s.cover_points if p.get("label")])
                   for s in self.states]
        samples = [(img, pts) for img, pts in samples if pts]
        n_pts = sum(len(pts) for _, pts in samples)
        if n_pts < 2:
            QMessageBox.information(
                self, "Not enough data",
                "Classify some points on a few images first, then train.\n\n"
                "Aim for at least a handful of points per class across images.",
            )
            return

        labels = [l["name"] for l in self.cover_config["labels"]]
        dlg = QProgressDialog("Training cover classifier…", None, 0, len(samples), self)
        dlg.setWindowModality(Qt.WindowModality.ApplicationModal)
        dlg.setMinimumDuration(0)
        dlg.setValue(0)

        worker = _CoverTrainWorker(self.point_clf, samples, labels)
        worker.progress.connect(lambda d, t: dlg.setValue(d))
        self._track_worker(worker)

        def _done(ok: bool):
            dlg.close()
            if ok:
                if self.output_dir:
                    self.point_clf.save(self.output_dir / "imagek_pointclf.pth")
                self.control_panel.set_cover_classifier_ready(True)
                self._status.showMessage(
                    f"Cover classifier trained on {n_pts} points. Use Auto-classify on new images."
                )
            else:
                QMessageBox.information(
                    self, "Need ≥2 classes",
                    "Training needs confirmed points from at least two different classes.",
                )

        worker.done.connect(_done)
        worker.start()

    def _autoclassify_cover(self):
        state = self._current_state()
        if state is None or not self.point_clf.is_trained:
            return
        targets = [p for p in state.cover_points if not p.get("label")]
        if not targets:
            self._status.showMessage("All points already have labels. Clear a point to re-predict.")
            return

        preds = self.point_clf.predict(state.image_bgr, targets)
        for p, (label, conf) in zip(targets, preds):
            p["label"] = label
            p["conf"] = conf
        self.canvas.set_cover_points(state.cover_points)
        self._on_cover_changed()

        # Review queue: lowest-confidence predictions first
        order = sorted(
            range(len(state.cover_points)),
            key=lambda i: state.cover_points[i].get("conf", 1.0),
        )
        flagged = sum(1 for p in state.cover_points
                      if p.get("conf") is not None and p["conf"] < LOW_CONFIDENCE)
        self.canvas.set_tool(TOOL_COVER)
        self.canvas.begin_review(order)
        self._status.showMessage(
            f"Auto-classified {len(targets)} points — {flagged} flagged for review (orange)."
        )

    def _retrain_cover_background(self):
        """Silently retrain the point classifier on all confirmed cover points."""
        if self._cover_retrain_worker and self._cover_retrain_worker.isRunning():
            return   # a retrain is already in flight — skip
        samples = [(s.image_bgr, [p for p in s.cover_points if p.get("label")])
                   for s in self.states]
        samples = [(img, pts) for img, pts in samples if pts]
        if sum(len(pts) for _, pts in samples) < 2:
            return

        labels = [l["name"] for l in self.cover_config["labels"]]
        # Train into a fresh classifier and swap it in on completion, so the
        # live classifier is never mutated while it might be used to predict.
        fresh = PointClassifier()
        worker = _CoverTrainWorker(fresh, samples, labels)
        self._cover_retrain_worker = worker
        self._track_worker(worker)

        def _done(ok: bool):
            if ok:
                self.point_clf = fresh
                if self.output_dir:
                    self.point_clf.save(self.output_dir / "imagek_pointclf.pth")
                self.control_panel.set_cover_classifier_ready(True)
                self._status.showMessage("Cover classifier updated with your corrections.")

        worker.done.connect(_done)
        self._status.showMessage("Updating cover classifier…")
        worker.start()

    # ------------------------------------------------------------------
    # Approval & saving
    # ------------------------------------------------------------------

    def _approve_current(self):
        state = self._current_state()
        if state is None:
            return

        if state.mask_footprint is None or not state.mask_footprint.any():
            answer = QMessageBox.question(
                self, "No coral mask",
                "No coral mask has been drawn for this image.\n"
                "Approve anyway (measurements will be empty)?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if answer == QMessageBox.StandardButton.No:
                return

        state.notes = self.control_panel.get_notes()
        state.approved = True
        was_auto = state.is_auto_processed

        # Mark as labeled (adds to training set regardless of origin)
        state.is_labeled = True

        # Sync canvas state back to state object
        self._sync_canvas_to_state()

        # Save annotated image
        ann = render_annotation(state)
        out_img = self.output_dir / (state.image_path.stem + "_annotated.jpg")
        cv2.imwrite(str(out_img), ann, [cv2.IMWRITE_JPEG_QUALITY, 92])

        # Write CSV row
        m = compute_measurements(state)
        if m and self.csv_writer:
            self.csv_writer.write_row(state, m)

        # Write benthic-cover CSV row if points were classified
        if self.cover_csv and state.cover_points:
            names = [l["name"] for l in self.cover_config["labels"]]
            counts, classified, total, percents = cover_engine.cover_stats(
                state.cover_points, names
            )
            self.cover_csv.write_row(
                state.image_path.name, self.cover_config.get("aoi_mode", "whole"),
                counts, classified, total, percents,
            )

        # Persist session state so it survives crashes / re-opens
        save_session(self.states, self.output_dir)

        self._status.showMessage(f"Saved: {out_img.name}")
        self.film_strip.update_item(self.current_index, True, was_auto)
        self._update_nav()
        self._update_ml_status()

        # If user corrected an auto-processed image, fold the correction back
        # into the model with a quick retrain on all labeled images.
        if was_auto and self.trainer.is_trained:
            self._retrain_background()

        # Likewise fold confirmed cover points back into the point classifier.
        if self.cover_config.get("enabled") and self.point_clf.is_trained:
            self._retrain_cover_background()

        # Move to next image
        if self.current_index < len(self.states) - 1:
            self.current_index += 1
            self._load_current()
        else:
            QMessageBox.information(
                self, "Batch Complete",
                f"All images reviewed.\n\nOutput saved to:\n{self.output_dir}",
            )

    # ------------------------------------------------------------------
    # ML training & auto-processing
    # ------------------------------------------------------------------

    def _update_ml_status(self):
        labeled = sum(1 for s in self.states if s.is_labeled)
        auto    = sum(1 for s in self.states if s.is_auto_processed)
        self.control_panel.update_ml_status(labeled, auto, self.trainer.is_trained)

    def _train_and_autoprocess(self):
        labeled = [s for s in self.states if s.is_labeled]
        if not labeled:
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.information(
                self, "No labeled images",
                "Approve at least one image manually before training.\n\n"
                "Work through several images using the normal tools, then click "
                "\"Train & Auto-process Remaining\" to let the model handle the rest.",
            )
            return

        # Train
        dlg = TrainingDialog(self.trainer, labeled, parent=self)
        if dlg.exec() == 0:   # cancelled
            return

        # Save model alongside output
        if self.output_dir:
            self.trainer.save(self.output_dir / "imagek_model.pth")

        # Auto-process unlabeled images
        unlabeled = [(i, s) for i, s in enumerate(self.states) if not s.is_labeled]
        if not unlabeled:
            self._update_ml_status()
            return

        auto_dlg = AutoProcessDialog(self.trainer, unlabeled, parent=self)
        auto_dlg.image_processed.connect(self._apply_auto_result)
        auto_dlg.all_done.connect(self._update_ml_status)
        auto_dlg.exec()

    def _apply_auto_result(self, index: int, mask):
        """Apply a mask predicted by the ML model to a state and update the UI."""
        if not (0 <= index < len(self.states)) or mask is None:
            return

        state = self.states[index]
        # Snapshot the current image before overwriting it so the user can undo
        # an auto-processed result applied to the image they're viewing.
        if index == self.current_index:
            self._push_undo()
        state.is_auto_processed = True
        state.mask_footprint = mask.astype(bool)
        state.mask_dead = auto_classify_mortality(
            state.mask_footprint, state.image_bgr,
            self.trainer.sat_threshold,
            self.trainer.val_threshold,
        )

        # Refresh the canvas if this is the currently displayed image
        if index == self.current_index:
            dead = state.mask_dead if state.mask_dead is not None \
                   else np.zeros_like(state.mask_footprint, dtype=bool)
            self.canvas.set_mask(state.mask_footprint, dead)
            self._update_stats()

        self.film_strip.update_item(index, state.approved, auto_processed=True)

    def _retrain_background(self):
        """Silently retrain on all labeled images after a user correction."""
        if self._retrain_worker and self._retrain_worker.isRunning():
            return   # previous retrain still in progress — skip

        labeled = [s for s in self.states if s.is_labeled]
        if not labeled:
            return

        class _RetrainWorker(QThread):
            def __init__(self, trainer, states):
                super().__init__()
                self._trainer = trainer
                self._states  = states

            def run(self):
                from core.experiment_trainer import UPDATE_EPOCHS
                self._trainer.train(self._states, epochs=UPDATE_EPOCHS)

        self._retrain_worker = _RetrainWorker(self.trainer, labeled)

        def _on_done():
            if self.output_dir:
                self.trainer.save(self.output_dir / "imagek_model.pth")
            self._status.showMessage("Model updated with your correction.")

        self._retrain_worker.finished.connect(_on_done)
        self._track_worker(self._retrain_worker)
        self._status.showMessage("Retraining model with correction…")
        self._retrain_worker.start()

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------

    def _navigate_to(self, index: int):
        """Jump to any image in the batch by index (called by film strip or keyboard)."""
        if not self.states or not (0 <= index < len(self.states)):
            return
        self._sync_canvas_to_state()
        self.current_index = index
        self._load_current()
        self._update_nav()

    def _go_prev(self):
        self._navigate_to(self.current_index - 1)

    def _go_next(self):
        self._navigate_to(self.current_index + 1)

    def _sync_canvas_to_state(self):
        state = self._current_state()
        if state is None:
            return
        cx, cy, r = self.canvas.get_scale_circle()
        state.scale_cx, state.scale_cy, state.scale_radius = cx, cy, r
        x1, y1, x2, y2 = self.canvas.get_scale_line()
        state.scale_x1, state.scale_y1, state.scale_x2, state.scale_y2 = x1, y1, x2, y2
        fp, dead = self.canvas.get_mask()
        state.mask_footprint = fp
        state.mask_dead = dead
        state.cover_points = self.canvas.get_cover_points()
        state.notes = self.control_panel.get_notes()

    def _update_nav(self):
        n = len(self.states)
        if n == 0:
            return
        state = self.states[self.current_index]
        check = " ✓" if state.approved else ""
        self._status.showMessage(
            f"Image {self.current_index + 1} / {n}  —  {state.image_path.name}{check}"
        )
        self.film_strip.set_current(self.current_index)

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def _update_stats(self):
        state = self._current_state()
        if state is None:
            self.stats_panel.update_stats(None)
            return
        m = compute_measurements(state)
        self.stats_panel.update_stats(m, state.scale_diameter_mm)

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------

    def _current_state(self) -> ImageState | None:
        if not self.states:
            return None
        return self.states[self.current_index]

    def _track_worker(self, worker):
        """Retain a strong reference to a running QThread until it finishes."""
        self._active_workers.add(worker)
        worker.finished.connect(lambda w=worker: self._active_workers.discard(w))

    # ------------------------------------------------------------------
    # Undo
    # ------------------------------------------------------------------

    def _capture_snapshot(self) -> dict | None:
        """Return a snapshot dict of the current image's annotation + scale state."""
        state = self._current_state()
        if state is None:
            return None
        return {
            "sam_points":     list(state.sam_points),
            "mask_footprint": state.mask_footprint.copy() if state.mask_footprint is not None else None,
            "mask_dead":      state.mask_dead.copy()      if state.mask_dead      is not None else None,
            "scale_type":     state.scale_type,
            "scale_cx":       state.scale_cx,
            "scale_cy":       state.scale_cy,
            "scale_radius":   state.scale_radius,
            "scale_x1":       state.scale_x1,
            "scale_y1":       state.scale_y1,
            "scale_x2":       state.scale_x2,
            "scale_y2":       state.scale_y2,
        }

    def _restore_snapshot(self, snapshot: dict):
        """Apply a snapshot dict back onto the current image and rebuild canvas visuals."""
        state = self._current_state()
        if state is None:
            return

        state.sam_points     = snapshot["sam_points"]
        state.mask_footprint = snapshot["mask_footprint"]
        state.mask_dead      = snapshot["mask_dead"]
        state.scale_type     = snapshot["scale_type"]
        state.scale_cx       = snapshot["scale_cx"]
        state.scale_cy       = snapshot["scale_cy"]
        state.scale_radius   = snapshot["scale_radius"]
        state.scale_x1       = snapshot["scale_x1"]
        state.scale_y1       = snapshot["scale_y1"]
        state.scale_x2       = snapshot["scale_x2"]
        state.scale_y2       = snapshot["scale_y2"]

        # Rebuild canvas scale visual for the correct mode
        self.canvas.set_scale_mode(state.scale_type)
        if state.scale_type == SCALE_LINE:
            self.canvas.set_scale_line(state.scale_x1, state.scale_y1,
                                       state.scale_x2, state.scale_y2)
        else:
            self.canvas.set_scale_circle(state.scale_cx, state.scale_cy, state.scale_radius)

        self.canvas.clear_sam_points()
        for x, y, lbl in state.sam_points:
            self.canvas.add_sam_point_visual(x, y, lbl)

        if state.mask_footprint is not None:
            dead = state.mask_dead if state.mask_dead is not None \
                   else np.zeros_like(state.mask_footprint, dtype=bool)
            self.canvas.set_mask(state.mask_footprint, dead)
        else:
            self.canvas.clear_mask()

        self._update_stats()

    def _push_undo(self):
        """Snapshot current state for undo; a new action invalidates the redo stack."""
        snap = self._capture_snapshot()
        if snap is None:
            return
        self._undo_stack.append(snap)
        if len(self._undo_stack) > 50:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def _undo(self):
        """Restore the most recent undo snapshot, saving current state for redo."""
        if not self._undo_stack:
            self._status.showMessage("Nothing to undo.")
            return
        current = self._capture_snapshot()
        if current is not None:
            self._redo_stack.append(current)
        self._restore_snapshot(self._undo_stack.pop())
        self._status.showMessage(f"Undone  ({len(self._undo_stack)} steps remaining)")

    def _redo(self):
        """Re-apply the most recently undone snapshot."""
        if not self._redo_stack:
            self._status.showMessage("Nothing to redo.")
            return
        current = self._capture_snapshot()
        if current is not None:
            self._undo_stack.append(current)
        self._restore_snapshot(self._redo_stack.pop())
        self._status.showMessage(f"Redone  ({len(self._redo_stack)} steps remaining)")

    # ------------------------------------------------------------------
    # Tool activation (canvas keyboard shortcuts → panel sync)
    # ------------------------------------------------------------------

    def _activate_tool(self, tool_id: str):
        """Set the active tool on both the canvas and the control-panel radio buttons."""
        self.canvas.set_tool(tool_id)
        self.control_panel.select_tool(tool_id)

    # ------------------------------------------------------------------
    # Keyboard shortcuts
    # ------------------------------------------------------------------

    def _setup_shortcuts(self):
        """
        Global keyboard shortcuts (work anywhere in the window).

        Tool shortcuts (W/A/S/D/E/R/[/]/F) are handled inside the canvas
        so they only fire when the canvas has focus (not while typing notes).

        These Ctrl/Cmd shortcuts are safe to make window-wide.
        """
        def _shortcut(key_seq, slot):
            sc = QShortcut(QKeySequence(key_seq), self)
            sc.activated.connect(slot)

        # Undo / Redo
        _shortcut("Ctrl+Z", self._undo)
        _shortcut("Ctrl+Shift+Z", self._redo)
        _shortcut("Ctrl+Y", self._redo)

        # Zoom  (Ctrl = Cmd on macOS)
        _shortcut("Ctrl+=", lambda: self.canvas.set_zoom(self.canvas.get_zoom() * 1.25))
        _shortcut("Ctrl++", lambda: self.canvas.set_zoom(self.canvas.get_zoom() * 1.25))
        _shortcut("Ctrl+-", lambda: self.canvas.set_zoom(self.canvas.get_zoom() / 1.25))

        # Approve & save
        _shortcut("Ctrl+Return", self._approve_current)
        _shortcut("Ctrl+Enter",  self._approve_current)

        # Navigation
        _shortcut("Ctrl+Left",  self._go_prev)
        _shortcut("Ctrl+Right", self._go_next)

        # Mask operations
        _shortcut("Ctrl+Backspace", self._clear_mask)
        _shortcut("Ctrl+Delete",    self._clear_sam_points)

    def _show_about(self):
        QMessageBox.about(
            self, "Coral Image Analyzer",
            "Coral Image Analyzer v1.0\n\n"
            "Semi-automated coral surface area and tissue mortality\n"
            "measurement from overhead photographs.\n\n"
            "Scale detection: OpenCV Hough circles\n"
            "Segmentation: SAM ViT-B (Meta AI)\n"
            "Mortality classification: HSV color thresholding",
        )

    def closeEvent(self, event):
        self._sync_canvas_to_state()
        # Wait for any background threads to finish so Qt doesn't abort on a
        # still-running QThread during interpreter shutdown.
        for worker in list(self._active_workers):
            if worker.isRunning():
                worker.wait(5000)
        event.accept()
