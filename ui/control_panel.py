from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QPushButton,
    QRadioButton, QButtonGroup, QSlider, QLabel, QTextEdit, QSpacerItem,
    QSizePolicy, QLayout, QAbstractButton, QAbstractSlider, QFrame,
)
from PyQt6.QtCore import Qt, pyqtSignal

from ui.image_canvas import (
    TOOL_NONE, TOOL_SAM_POS, TOOL_SAM_NEG,
    TOOL_BRUSH_ADD, TOOL_BRUSH_ERASE, TOOL_BRUSH_DEAD, TOOL_BRUSH_ALIVE,
    TOOL_MEASURE,
)
from core.cover import AOI_WHOLE, AOI_DRAWN

SAT_DEFAULT = 40
VAL_DEFAULT = 180


class ControlPanel(QWidget):
    tool_changed = pyqtSignal(str)
    brush_size_changed = pyqtSignal(int)
    run_sam_requested = pyqtSignal()
    run_detect_scale_requested = pyqtSignal()
    clear_points_requested = pyqtSignal()
    clear_mask_requested = pyqtSignal()
    sat_threshold_changed = pyqtSignal(int)
    val_threshold_changed = pyqtSignal(int)
    train_requested = pyqtSignal()
    all_dead_requested = pyqtSignal()
    all_alive_requested = pyqtSignal()
    mortality_edit_started = pyqtSignal()   # slider pressed — snapshot for undo
    cover_generate_requested = pyqtSignal()
    cover_draw_aoi_requested = pyqtSignal()
    cover_label_selected = pyqtSignal(str)
    cover_train_requested = pyqtSignal()
    cover_autoclassify_requested = pyqtSignal()
    cover_zoom_changed = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        # Tool group shared across Step 2 and Step 3
        self._tool_group = QButtonGroup(self)
        self._tool_group.buttonClicked.connect(self._on_tool_selected)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 10, 8, 10)
        layout.setSpacing(20)
        # SetMinimumSize ensures the widget reports its true content height to a
        # parent QScrollArea so a scrollbar appears instead of content squishing.
        layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)

        layout.addWidget(self._build_ml_group())
        layout.addWidget(self._build_scale_group())
        layout.addWidget(self._build_coral_group())
        layout.addWidget(self._build_mortality_group())
        layout.addWidget(self._build_cover_group())
        layout.addWidget(self._build_notes_group())
        # NOTE: the "Approve & Save" button lives in the main window, pinned
        # below the measurements panel so it is always visible regardless of
        # how far the control panel is scrolled.

        # Prevent buttons/sliders from stealing keyboard focus from the canvas.
        # The notes QTextEdit is deliberately excluded so typing still works.
        for w in self.findChildren(QAbstractButton):
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for w in self.findChildren(QAbstractSlider):
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    # ── ML Model ──────────────────────────────────────────────────────

    def _build_ml_group(self) -> QGroupBox:
        group = QGroupBox("ML Model")
        layout = QVBoxLayout(group)
        layout.setSpacing(6)

        self._ml_status_lbl = QLabel("Label images manually, then train.")
        self._ml_status_lbl.setWordWrap(True)
        self._ml_status_lbl.setStyleSheet("color: #888; font-size: 11px;")
        layout.addWidget(self._ml_status_lbl)

        self._train_btn = QPushButton("Train & Auto-process Remaining")
        self._train_btn.setEnabled(False)
        self._train_btn.setToolTip(
            "Train the segmentation model on your labeled images,\n"
            "then auto-fill masks for all remaining images."
        )
        self._train_btn.clicked.connect(self.train_requested.emit)
        layout.addWidget(self._train_btn)

        group.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        return group

    def update_ml_status(self, labeled: int, auto: int, trained: bool):
        """Update the ML group status label and button state."""
        if labeled == 0:
            self._ml_status_lbl.setText("Label images manually, then train.")
            self._train_btn.setText("Train & Auto-process Remaining")
            self._train_btn.setEnabled(False)
        elif not trained:
            self._ml_status_lbl.setText(
                f"{labeled} image(s) labeled — ready to train."
            )
            self._train_btn.setText("Train & Auto-process Remaining")
            self._train_btn.setEnabled(True)
        else:
            parts = [f"Trained on {labeled} image(s)."]
            if auto:
                parts.append(f"{auto} auto-processed.")
            self._ml_status_lbl.setText("  ".join(parts))
            self._train_btn.setText("Retrain on All Labeled")
            self._train_btn.setEnabled(True)

    # ── Step 1 ────────────────────────────────────────────────────────

    def _build_scale_group(self) -> QGroupBox:
        group = QGroupBox("Step 1 — Scale")
        layout = QVBoxLayout(group)
        layout.setSpacing(6)

        self._detect_btn = QPushButton("Auto-detect Scale Ring")
        self._detect_btn.clicked.connect(self.run_detect_scale_requested.emit)
        layout.addWidget(self._detect_btn)

        self._scale_hint = QLabel(
            "• Yellow handle — drag to move\n"
            "• Orange handles — drag to resize\n"
            "• Space + drag — pan"
        )
        self._scale_hint.setStyleSheet("color: #888; font-size: 11px;")
        layout.addWidget(self._scale_hint)

        # Ruler / distance measurement tool
        ruler_rb = QRadioButton("📏 Measure distance  [M]")
        ruler_rb.setProperty("tool_id", TOOL_MEASURE)
        ruler_rb.setToolTip("Drag on the image to measure a scale-referenced distance")
        self._tool_group.addButton(ruler_rb, len(self._tool_group.buttons()))
        layout.addWidget(ruler_rb)

        group.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        return group

    def set_scale_type(self, scale_type: str):
        """Update Step 1 labels to match the active scale reference type."""
        if scale_type == "line":
            self._detect_btn.setEnabled(False)
            self._detect_btn.setText("Auto-detect (ring only)")
            self._scale_hint.setText(
                "• Drag the two orange endpoints\n"
                "  onto the scale bar\n"
                "• Space + drag — pan"
            )
        else:
            self._detect_btn.setEnabled(True)
            self._detect_btn.setText("Auto-detect Scale Ring")
            self._scale_hint.setText(
                "• Yellow handle — drag to move\n"
                "• Orange handles — drag to resize\n"
                "• Space + drag — pan"
            )

    # ── Collapsible tip ───────────────────────────────────────────────

    def _build_tip_box(self, lines: list[str]) -> QWidget:
        """
        Returns a small collapsible tip widget.  A toggle button labelled
        "ℹ Tip" / "ℹ Tip ▾" reveals/hides a styled text block.
        """
        outer = QWidget()
        outer_lay = QVBoxLayout(outer)
        outer_lay.setContentsMargins(0, 0, 0, 0)
        outer_lay.setSpacing(0)

        toggle_btn = QPushButton("ℹ  Tip: how to get the best mask  ▸")
        toggle_btn.setCheckable(True)
        toggle_btn.setChecked(False)
        toggle_btn.setStyleSheet(
            "QPushButton { text-align: left; background: transparent;"
            " color: #7ab3d4; font-size: 11px; border: none; padding: 2px 0; }"
            "QPushButton:hover { color: #a0ccee; }"
        )
        outer_lay.addWidget(toggle_btn)

        # Body panel (initially hidden)
        body = QFrame()
        body.setFrameShape(QFrame.Shape.NoFrame)
        body.setStyleSheet(
            "QFrame { background: #1e3040; border-radius: 4px; }"
        )
        body_lay = QVBoxLayout(body)
        body_lay.setContentsMargins(8, 6, 8, 6)
        body_lay.setSpacing(3)
        for line in lines:
            lbl = QLabel(line)
            lbl.setWordWrap(True)
            lbl.setStyleSheet("color: #a8c8e0; font-size: 11px; background: transparent;")
            body_lay.addWidget(lbl)
        body.setVisible(False)
        outer_lay.addWidget(body)

        def _toggle(checked: bool):
            body.setVisible(checked)
            arrow = "▾" if checked else "▸"
            toggle_btn.setText(f"ℹ  Tip: how to get the best mask  {arrow}")

        toggle_btn.toggled.connect(_toggle)
        return outer

    # ── Step 2 ────────────────────────────────────────────────────────

    def _build_coral_group(self) -> QGroupBox:
        group = QGroupBox("Step 2 — Coral Mask")
        layout = QVBoxLayout(group)
        layout.setSpacing(6)

        btn_row = QHBoxLayout()
        clear_pts_btn = QPushButton("Clear Points")
        clear_pts_btn.clicked.connect(self.clear_points_requested.emit)
        btn_row.addWidget(clear_pts_btn)
        clear_mask_btn = QPushButton("Clear Mask")
        clear_mask_btn.clicked.connect(self.clear_mask_requested.emit)
        btn_row.addWidget(clear_mask_btn)
        layout.addLayout(btn_row)

        layout.addWidget(QLabel("Tool:"))
        tools = [
            (TOOL_SAM_POS,     "➕ Add point — coral  [W]"),
            (TOOL_SAM_NEG,     "➖ Add point — background  [A]"),
            (TOOL_BRUSH_ADD,   "🖌  Brush — add to mask  [S]"),
            (TOOL_BRUSH_ERASE, "⬜ Brush — erase from mask  [D]"),
        ]
        for tool_id, label in tools:
            rb = QRadioButton(label)
            rb.setProperty("tool_id", tool_id)
            self._tool_group.addButton(rb, len(self._tool_group.buttons()))
            layout.addWidget(rb)

        tip = self._build_tip_box([
            "1. Place 1–2 ➕ points in the coral center",
            "2. Place 1 ➖ point in clear background",
            "3. Refine edges with the brush  (S / D)",
            "⚠ Avoid placing many points near edges — this degrades the mask.",
        ])
        layout.addWidget(tip)

        layout.addWidget(self._build_brush_slider())
        group.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        return group

    # ── Step 3 ────────────────────────────────────────────────────────

    def _build_mortality_group(self) -> QGroupBox:
        group = QGroupBox("Step 3 — Mortality")
        layout = QVBoxLayout(group)
        layout.setSpacing(6)

        layout.addWidget(QLabel("Auto-classify white (bleached) pixels:"))

        # Saturation threshold
        sat_row = QHBoxLayout()
        sat_row.addWidget(QLabel("Max saturation:"))
        self._sat_slider = QSlider(Qt.Orientation.Horizontal)
        self._sat_slider.setRange(0, 255)
        self._sat_slider.setValue(SAT_DEFAULT)
        self._sat_label = QLabel(str(SAT_DEFAULT))
        self._sat_slider.valueChanged.connect(lambda v: (
            self._sat_label.setText(str(v)),
            self.sat_threshold_changed.emit(v),
        ))
        self._sat_slider.sliderPressed.connect(self.mortality_edit_started.emit)
        sat_row.addWidget(self._sat_slider)
        sat_row.addWidget(self._sat_label)
        layout.addLayout(sat_row)

        # Brightness threshold
        val_row = QHBoxLayout()
        val_row.addWidget(QLabel("Min brightness:"))
        self._val_slider = QSlider(Qt.Orientation.Horizontal)
        self._val_slider.setRange(0, 255)
        self._val_slider.setValue(VAL_DEFAULT)
        self._val_label = QLabel(str(VAL_DEFAULT))
        self._val_slider.valueChanged.connect(lambda v: (
            self._val_label.setText(str(v)),
            self.val_threshold_changed.emit(v),
        ))
        self._val_slider.sliderPressed.connect(self.mortality_edit_started.emit)
        val_row.addWidget(self._val_slider)
        val_row.addWidget(self._val_label)
        layout.addLayout(val_row)

        # Reset button
        reset_btn = QPushButton("Reset to Defaults")
        reset_btn.setToolTip(
            f"Reset to saturation={SAT_DEFAULT}, brightness={VAL_DEFAULT}"
        )
        reset_btn.clicked.connect(self._reset_mortality_sliders)
        layout.addWidget(reset_btn)

        # Manual paint tools
        layout.addWidget(QLabel("Manual paint:"))
        paint_row = QHBoxLayout()
        for tool_id, label in ((TOOL_BRUSH_DEAD, "🔴 Dead  [E]"), (TOOL_BRUSH_ALIVE, "🟢 Alive  [R]")):
            rb = QRadioButton(label)
            rb.setProperty("tool_id", tool_id)
            self._tool_group.addButton(rb, len(self._tool_group.buttons()))
            paint_row.addWidget(rb)
        layout.addLayout(paint_row)

        # Fill-all shortcuts
        fill_row = QHBoxLayout()
        all_dead_btn = QPushButton("All Dead")
        all_dead_btn.setToolTip("Mark the entire coral mask as dead tissue")
        all_dead_btn.clicked.connect(self.all_dead_requested.emit)
        all_alive_btn = QPushButton("All Alive")
        all_alive_btn.setToolTip("Mark the entire coral mask as alive tissue")
        all_alive_btn.clicked.connect(self.all_alive_requested.emit)
        fill_row.addWidget(all_dead_btn)
        fill_row.addWidget(all_alive_btn)
        layout.addLayout(fill_row)

        group.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        return group

    # ── Benthic cover ─────────────────────────────────────────────────

    def _build_cover_group(self) -> QGroupBox:
        # Point count, layout, and AOI mode are configured in batch settings;
        # this panel handles per-image actions: drawing the AOI, generating
        # points, and classifying them.
        self._cover_group = QGroupBox("Benthic Cover")
        layout = QVBoxLayout(self._cover_group)
        layout.setSpacing(6)

        self._draw_aoi_btn = QPushButton("Draw AOI on image")
        self._draw_aoi_btn.setEnabled(False)
        self._draw_aoi_btn.setVisible(False)
        self._draw_aoi_btn.clicked.connect(self.cover_draw_aoi_requested.emit)
        layout.addWidget(self._draw_aoi_btn)

        self._generate_btn = QPushButton("Generate Points")
        self._generate_btn.clicked.connect(self.cover_generate_requested.emit)
        layout.addWidget(self._generate_btn)

        # How far to zoom in on each point while classifying
        zoom_row = QHBoxLayout()
        zoom_row.addWidget(QLabel("Classify zoom:"))
        self._cover_zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self._cover_zoom_slider.setRange(1, 10)   # 1 = wide, 10 = very close
        self._cover_zoom_slider.setValue(4)
        self._cover_zoom_slider.setToolTip("How far to zoom in on each point during classification")
        self._cover_zoom_slider.valueChanged.connect(self.cover_zoom_changed.emit)
        zoom_row.addWidget(self._cover_zoom_slider)
        layout.addLayout(zoom_row)

        # Auto-classifier (CoralNet-style)
        clf_row = QHBoxLayout()
        self._cover_train_btn = QPushButton("Train classifier")
        self._cover_train_btn.setToolTip(
            "Train a point classifier on all your confirmed cover points"
        )
        self._cover_train_btn.clicked.connect(self.cover_train_requested.emit)
        self._cover_autoclf_btn = QPushButton("Auto-classify")
        self._cover_autoclf_btn.setToolTip(
            "Predict labels for this image's points; uncertain ones are flagged orange"
        )
        self._cover_autoclf_btn.setEnabled(False)
        self._cover_autoclf_btn.clicked.connect(self.cover_autoclassify_requested.emit)
        clf_row.addWidget(self._cover_train_btn)
        clf_row.addWidget(self._cover_autoclf_btn)
        layout.addLayout(clf_row)

        layout.addWidget(QLabel("Click a class or press 1–9 to label\nthe highlighted point (auto-advances):"))
        self._cover_palette = QWidget()
        self._palette_layout = QVBoxLayout(self._cover_palette)
        self._palette_layout.setContentsMargins(0, 0, 0, 0)
        self._palette_layout.setSpacing(2)
        self._cover_label_group = QButtonGroup(self)
        self._cover_label_group.buttonClicked.connect(self._on_cover_label_clicked)
        layout.addWidget(self._cover_palette)

        self._cover_summary = QLabel("No points yet.")
        self._cover_summary.setWordWrap(True)
        self._cover_summary.setStyleSheet("color:#aaa; font-size:11px;")
        layout.addWidget(self._cover_summary)

        self._cover_group.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._cover_group.setVisible(False)   # hidden until enabled for the batch
        return self._cover_group

    def _on_cover_label_clicked(self, button):
        self.cover_label_selected.emit(button.property("label_name"))

    def set_cover_enabled(self, enabled: bool):
        """Show or hide the whole benthic-cover group for this batch."""
        self._cover_group.setVisible(enabled)

    def set_cover_aoi_mode(self, mode: str):
        """The Draw-AOI button only applies to rectangle/circle modes."""
        drawable = mode in AOI_DRAWN
        self._draw_aoi_btn.setVisible(drawable)
        self._draw_aoi_btn.setEnabled(drawable)

    def set_cover_labels(self, labels: list[dict]):
        """Rebuild the class palette from a list of {"name","color"} dicts."""
        for btn in list(self._cover_label_group.buttons()):
            self._cover_label_group.removeButton(btn)
            btn.deleteLater()
        for i, lbl in enumerate(labels):
            prefix = f"{i + 1}  " if i < 9 else ""   # 1–9 are hotkeys
            btn = QPushButton(prefix + lbl["name"])
            btn.setProperty("label_name", lbl["name"])
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setStyleSheet(
                f"QPushButton {{ text-align:left; padding:4px 6px;"
                f" border:1px solid #555; border-radius:3px;"
                f" border-left:12px solid {lbl['color']}; }}"
                f"QPushButton:hover {{ background:#3a5a7a; color:white; }}"
            )
            self._cover_label_group.addButton(btn)
            self._palette_layout.addWidget(btn)

    def set_cover_config(self, config: dict):
        """Apply a batch cover configuration (enable, AOI mode, zoom, labels)."""
        self.set_cover_enabled(bool(config.get("enabled", False)))
        self.set_cover_aoi_mode(config.get("aoi_mode", AOI_WHOLE))
        self._cover_zoom_slider.setValue(int(config.get("zoom_level", 4)))
        self.set_cover_labels(config.get("labels", []))

    def selected_cover_label(self) -> str | None:
        btn = self._cover_label_group.checkedButton()
        return btn.text() if btn else None

    def set_cover_classifier_ready(self, ready: bool):
        self._cover_autoclf_btn.setEnabled(ready)

    def update_cover_summary(self, text: str):
        self._cover_summary.setText(text)

    # ── Notes ─────────────────────────────────────────────────────────

    def _build_notes_group(self) -> QGroupBox:
        group = QGroupBox("Notes")
        layout = QVBoxLayout(group)
        self._notes_edit = QTextEdit()
        self._notes_edit.setPlaceholderText("Optional notes for this image…")
        self._notes_edit.setFixedHeight(80)
        layout.addWidget(self._notes_edit)
        group.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        return group

    def _build_brush_slider(self) -> QWidget:
        w = QWidget()
        row = QHBoxLayout(w)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("Brush radius  [ ] :"))
        self._brush_slider = QSlider(Qt.Orientation.Horizontal)
        self._brush_slider.setRange(2, 200)
        self._brush_slider.setValue(30)
        self._brush_label = QLabel("30 px")
        self._brush_slider.valueChanged.connect(lambda v: (
            self._brush_label.setText(f"{v} px"),
            self.brush_size_changed.emit(v),
        ))
        row.addWidget(self._brush_slider)
        row.addWidget(self._brush_label)
        return w

    # ── Slots ─────────────────────────────────────────────────────────

    def _on_tool_selected(self, button):
        tool_id = button.property("tool_id")
        if tool_id:
            self.tool_changed.emit(tool_id)

    def _reset_mortality_sliders(self):
        self._sat_slider.setValue(SAT_DEFAULT)
        self._val_slider.setValue(VAL_DEFAULT)

    def deselect_tool(self):
        self._tool_group.setExclusive(False)
        for btn in self._tool_group.buttons():
            btn.setChecked(False)
        self._tool_group.setExclusive(True)
        self.tool_changed.emit(TOOL_NONE)

    def set_sam_running(self, running: bool):
        pass  # SAM now runs automatically; no button to update

    def get_notes(self) -> str:
        return self._notes_edit.toPlainText()

    def set_notes(self, text: str):
        self._notes_edit.setPlainText(text)

    def select_tool(self, tool_id: str):
        """Programmatically activate a tool radio button (e.g. from a keyboard shortcut)."""
        for btn in self._tool_group.buttons():
            if btn.property("tool_id") == tool_id:
                btn.setChecked(True)
                # setChecked fires buttonClicked only when the button was unchecked;
                # emit manually to guarantee the tool_changed signal fires.
                self.tool_changed.emit(tool_id)
                return

    def set_brush_slider(self, value: int):
        """Update the brush-size slider (e.g. when [ / ] keys are pressed in the canvas)."""
        self._brush_slider.setValue(max(2, min(200, value)))

    @property
    def sat_threshold(self) -> int:
        return self._sat_slider.value()

    @property
    def val_threshold(self) -> int:
        return self._val_slider.value()
