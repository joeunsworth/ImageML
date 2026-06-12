from pathlib import Path

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QFileDialog, QListWidget, QDoubleSpinBox,
    QDialogButtonBox, QGroupBox, QMessageBox, QRadioButton, QButtonGroup,
)
from PyQt6.QtCore import Qt

from core.measurements import SCALE_RING, SCALE_LINE
from core.session_store import load_batch_settings

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


class BatchDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Open Image Batch")
        self.setMinimumWidth(520)
        self.setMinimumHeight(420)

        self._image_paths: list[Path] = []
        self._output_dir: Path | None = None

        layout = QVBoxLayout(self)

        # --- Image folder ---
        folder_group = QGroupBox("Image Folder")
        folder_layout = QHBoxLayout(folder_group)
        self._folder_edit = QLineEdit()
        self._folder_edit.setReadOnly(True)
        self._folder_edit.setPlaceholderText("Select a folder containing images…")
        browse_btn = QPushButton("Browse…")
        browse_btn.clicked.connect(self._browse_folder)
        folder_layout.addWidget(self._folder_edit)
        folder_layout.addWidget(browse_btn)
        layout.addWidget(folder_group)

        # --- Image list preview ---
        self._image_list = QListWidget()
        self._image_list.setMaximumHeight(150)
        layout.addWidget(QLabel("Images found:"))
        layout.addWidget(self._image_list)

        # --- Scale reference ---
        scale_group = QGroupBox("Scale Reference")
        scale_layout = QVBoxLayout(scale_group)

        # Scale type: ring (circular) vs line (straight ruler/bar)
        type_row = QHBoxLayout()
        type_row.addWidget(QLabel("Type:"))
        self._scale_type_group = QButtonGroup(self)
        self._ring_radio = QRadioButton("Ring (circular)")
        self._ring_radio.setChecked(True)
        self._line_radio = QRadioButton("Straight (ruler / bar)")
        self._scale_type_group.addButton(self._ring_radio)
        self._scale_type_group.addButton(self._line_radio)
        type_row.addWidget(self._ring_radio)
        type_row.addWidget(self._line_radio)
        type_row.addStretch()
        scale_layout.addLayout(type_row)

        # Known length
        len_row = QHBoxLayout()
        self._diam_label = QLabel("Inner diameter of scale ring:")
        len_row.addWidget(self._diam_label)
        self._diam_spin = QDoubleSpinBox()
        self._diam_spin.setRange(1.0, 1000.0)
        self._diam_spin.setValue(50.0)
        self._diam_spin.setDecimals(1)
        self._diam_spin.setSuffix(" mm")
        self._diam_spin.setMinimumWidth(120)
        len_row.addWidget(self._diam_spin)
        len_row.addStretch()
        scale_layout.addLayout(len_row)

        # Shown when a previously-started batch is detected
        self._resume_label = QLabel()
        self._resume_label.setStyleSheet("color: #4a9cca; font-size: 11px;")
        self._resume_label.setWordWrap(True)
        self._resume_label.setVisible(False)
        scale_layout.addWidget(self._resume_label)

        self._scale_type_group.buttonClicked.connect(self._on_scale_type_changed)
        layout.addWidget(scale_group)

        # --- Output folder ---
        out_group = QGroupBox("Output Folder")
        out_layout = QHBoxLayout(out_group)
        self._out_edit = QLineEdit()
        self._out_edit.setReadOnly(True)
        self._out_edit.setPlaceholderText("Defaults to <image folder>/output")
        out_browse = QPushButton("Browse…")
        out_browse.clicked.connect(self._browse_output)
        out_layout.addWidget(self._out_edit)
        out_layout.addWidget(out_browse)
        layout.addWidget(out_group)

        # --- Buttons ---
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _on_scale_type_changed(self):
        if self._line_radio.isChecked():
            self._diam_label.setText("Known length of scale bar:")
        else:
            self._diam_label.setText("Inner diameter of scale ring:")

    def _browse_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Image Folder")
        if not folder:
            return
        self._folder_edit.setText(folder)
        self._scan_folder(Path(folder))

    def _scan_folder(self, folder: Path):
        self._image_paths = sorted(
            p for p in folder.iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        )
        self._image_list.clear()
        for p in self._image_paths:
            self._image_list.addItem(p.name)
        if not self._output_dir:
            default_out = folder / "output"
            self._out_edit.setText(str(default_out))
            self._output_dir = default_out
        self._maybe_load_saved_settings()

    def _browse_output(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Output Folder")
        if folder:
            self._out_edit.setText(folder)
            self._output_dir = Path(folder)
            self._maybe_load_saved_settings()

    def _maybe_load_saved_settings(self):
        """Pre-fill scale type and length from a previously-started batch."""
        if not self._output_dir:
            return
        settings = load_batch_settings(self._output_dir)
        if not settings:
            self._resume_label.setVisible(False)
            return

        if settings.get("scale_type") == SCALE_LINE:
            self._line_radio.setChecked(True)
        else:
            self._ring_radio.setChecked(True)
        self._on_scale_type_changed()

        length = settings.get("scale_length_mm")
        if length:
            self._diam_spin.setValue(float(length))

        self._resume_label.setText(
            "↩ Resuming a previous batch — scale settings loaded (edit if needed)."
        )
        self._resume_label.setVisible(True)

    def _on_accept(self):
        if not self._image_paths:
            QMessageBox.warning(self, "No images", "Please select a folder containing images.")
            return
        if self._diam_spin.value() <= 0:
            QMessageBox.warning(self, "Invalid diameter", "Enter the inner diameter of the scale ring.")
            return
        self.accept()

    def get_result(self) -> tuple[list[Path], float, Path, str]:
        """Returns (image_paths, length_mm, output_dir, scale_type)."""
        out = self._output_dir or (Path(self._folder_edit.text()) / "output")
        scale_type = SCALE_LINE if self._line_radio.isChecked() else SCALE_RING
        return self._image_paths, self._diam_spin.value(), out, scale_type
