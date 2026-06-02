from pathlib import Path

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QFileDialog, QListWidget, QDoubleSpinBox,
    QDialogButtonBox, QGroupBox, QMessageBox,
)
from PyQt6.QtCore import Qt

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

        # --- Scale diameter ---
        scale_group = QGroupBox("Scale Reference")
        scale_layout = QHBoxLayout(scale_group)
        scale_layout.addWidget(QLabel("Inner diameter of scale ring:"))
        self._diam_spin = QDoubleSpinBox()
        self._diam_spin.setRange(1.0, 1000.0)
        self._diam_spin.setValue(50.0)
        self._diam_spin.setDecimals(1)
        self._diam_spin.setSuffix(" mm")
        self._diam_spin.setMinimumWidth(120)
        scale_layout.addWidget(self._diam_spin)
        scale_layout.addStretch()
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

    def _browse_output(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Output Folder")
        if folder:
            self._out_edit.setText(folder)
            self._output_dir = Path(folder)

    def _on_accept(self):
        if not self._image_paths:
            QMessageBox.warning(self, "No images", "Please select a folder containing images.")
            return
        if self._diam_spin.value() <= 0:
            QMessageBox.warning(self, "Invalid diameter", "Enter the inner diameter of the scale ring.")
            return
        self.accept()

    def get_result(self) -> tuple[list[Path], float, Path]:
        """Returns (image_paths, diameter_mm, output_dir)."""
        out = self._output_dir or (Path(self._folder_edit.text()) / "output")
        return self._image_paths, self._diam_spin.value(), out
