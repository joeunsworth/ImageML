"""
TrainingDialog — shows epoch progress while ExperimentTrainer.train() runs
in a background QThread.

Usage:
    dlg = TrainingDialog(trainer, labeled_states, parent=self)
    dlg.training_complete.connect(self._on_trained)
    dlg.exec()
"""
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QProgressBar, QPushButton,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal


class _TrainWorker(QThread):
    progress = pyqtSignal(int, int, float)   # epoch, total_epochs, avg_loss
    finished = pyqtSignal()

    def __init__(self, trainer, labeled_states, epochs=None):
        super().__init__()
        self._trainer = trainer
        self._states  = labeled_states
        self._epochs  = epochs
        self._cancel  = False

    def run(self):
        self._trainer.train(
            self._states,
            epochs=self._epochs,
            progress_cb=lambda e, t, l: self.progress.emit(e, t, l),
            cancel_check=lambda: self._cancel,
        )
        self.finished.emit()

    def request_cancel(self):
        self._cancel = True


class TrainingDialog(QDialog):
    training_complete = pyqtSignal()

    def __init__(self, trainer, labeled_states, parent=None, epochs=None):
        super().__init__(parent)
        self.setWindowTitle("Training Model")
        self.setMinimumWidth(400)
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        # Prevent accidental close via the window chrome
        self.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, False)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        self._status_lbl = QLabel(f"Training on {len(labeled_states)} labeled image(s)…")
        layout.addWidget(self._status_lbl)

        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setValue(0)
        layout.addWidget(self._bar)

        self._loss_lbl = QLabel("Loss: —")
        self._loss_lbl.setStyleSheet("color: #888; font-size: 11px;")
        layout.addWidget(self._loss_lbl)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self._action_btn = QPushButton("Cancel")
        self._action_btn.clicked.connect(self._on_cancel)
        btn_row.addWidget(self._action_btn)
        layout.addLayout(btn_row)

        self._worker = _TrainWorker(trainer, labeled_states, epochs)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.start()

    def _on_progress(self, epoch: int, total: int, loss: float):
        self._bar.setValue(int(epoch / total * 100))
        self._status_lbl.setText(f"Training… epoch {epoch} / {total}")
        self._loss_lbl.setText(f"Loss: {loss:.4f}")

    def _on_finished(self):
        self._bar.setValue(100)
        self._status_lbl.setText("Training complete.")
        self._loss_lbl.setText("")
        self._action_btn.setText("Continue")
        self._action_btn.clicked.disconnect()
        self._action_btn.clicked.connect(self.accept)
        self.training_complete.emit()

    def _on_cancel(self):
        self._worker.request_cancel()
        self._status_lbl.setText("Cancelling…")
        self._action_btn.setEnabled(False)
        self._worker.finished.connect(self.reject)
