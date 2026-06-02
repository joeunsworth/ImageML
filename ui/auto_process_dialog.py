"""
AutoProcessDialog — runs ExperimentTrainer.predict_mask() on every unlabeled
image in the batch, emitting results one at a time so main_window can apply
them while the dialog is still open.

Usage:
    pairs = [(i, state) for i, state in enumerate(states) if not state.is_labeled]
    dlg = AutoProcessDialog(trainer, pairs, parent=self)
    dlg.image_processed.connect(self._apply_auto_result)
    dlg.all_done.connect(self._on_auto_done)
    dlg.exec()
"""
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QProgressBar, QPushButton,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal


class _AutoWorker(QThread):
    image_done = pyqtSignal(int, object)   # (batch_index, mask_ndarray | None)
    finished   = pyqtSignal()

    def __init__(self, trainer, pairs):
        super().__init__()
        self._trainer = trainer
        self._pairs   = pairs           # list of (index, ImageState)
        self._cancel  = False

    def run(self):
        for idx, state in self._pairs:
            if self._cancel:
                break
            mask = self._trainer.predict_mask(state.image_bgr)
            self.image_done.emit(idx, mask)
        self.finished.emit()

    def request_cancel(self):
        self._cancel = True


class AutoProcessDialog(QDialog):
    """
    Signals
    -------
    image_processed(index, mask)
        Emitted after each image.  mask is a uint8 ndarray (0/255) or None.
    all_done()
        Emitted when every image has been processed (or cancelled).
    """
    image_processed = pyqtSignal(int, object)
    all_done        = pyqtSignal()

    def __init__(self, trainer, pairs, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Auto-processing Images")
        self.setMinimumWidth(380)
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, False)

        self._total = len(pairs)
        self._done  = 0

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        self._status_lbl = QLabel(f"Processing 0 / {self._total} images…")
        layout.addWidget(self._status_lbl)

        self._bar = QProgressBar()
        self._bar.setRange(0, self._total)
        self._bar.setValue(0)
        layout.addWidget(self._bar)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self._action_btn = QPushButton("Cancel")
        self._action_btn.clicked.connect(self._on_cancel)
        btn_row.addWidget(self._action_btn)
        layout.addLayout(btn_row)

        self._worker = _AutoWorker(trainer, pairs)
        self._worker.image_done.connect(self._on_image_done)
        self._worker.finished.connect(self._on_finished)
        self._worker.start()

    def _on_image_done(self, idx: int, mask):
        self._done += 1
        self._bar.setValue(self._done)
        self._status_lbl.setText(f"Processing {self._done} / {self._total} images…")
        self.image_processed.emit(idx, mask)

    def _on_finished(self):
        self._status_lbl.setText(f"Done — {self._done} image(s) processed.")
        self._action_btn.setText("Close")
        self._action_btn.clicked.disconnect()
        self._action_btn.clicked.connect(self.accept)
        self.all_done.emit()

    def _on_cancel(self):
        self._worker.request_cancel()
        self._status_lbl.setText("Cancelling…")
        self._action_btn.setEnabled(False)
        self._worker.finished.connect(self._on_finished)
