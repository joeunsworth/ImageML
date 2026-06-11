from PyQt6.QtWidgets import QWidget, QVBoxLayout, QGroupBox, QLabel, QGridLayout
from PyQt6.QtCore import Qt
from typing import Optional
from core.measurements import Measurements


class StatsPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(180)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        group = QGroupBox("Measurements")
        grid = QGridLayout(group)
        grid.setVerticalSpacing(6)

        def row(label_text: str, row_idx: int) -> QLabel:
            lbl = QLabel(label_text)
            lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
            val = QLabel("—")
            val.setAlignment(Qt.AlignmentFlag.AlignLeft)
            val.setStyleSheet("font-weight: bold;")
            grid.addWidget(lbl, row_idx, 0)
            grid.addWidget(val, row_idx, 1)
            return val

        self._scale_val = row("Scale (px/mm):", 0)
        self._coral_val = row("Coral area:", 1)
        self._alive_val = row("Alive area:", 2)
        self._dead_val  = row("Dead area:", 3)
        self._mort_val  = row("Mortality:", 4)
        self._feret_val = row("Feret diameter:", 5)
        self._perim_val = row("Perimeter:", 6)

        layout.addWidget(group)
        layout.addStretch()

    def update_stats(self, measurements: Optional[Measurements], diameter_mm: float = 0):
        if measurements is None:
            for v in (self._scale_val, self._coral_val, self._alive_val, self._dead_val,
                      self._mort_val, self._feret_val, self._perim_val):
                v.setText("—")
            return

        self._scale_val.setText(f"{measurements.px_per_mm:.2f}")
        self._coral_val.setText(f"{measurements.coral_area_cm2:.4f} cm²")
        self._alive_val.setText(f"{measurements.alive_area_cm2:.4f} cm²")
        self._dead_val.setText(f"{measurements.dead_area_cm2:.4f} cm²")
        self._feret_val.setText(f"{measurements.feret_diameter_mm:.2f} mm")
        self._perim_val.setText(f"{measurements.perimeter_mm:.2f} mm")

        pct = measurements.pct_mortality
        color = "#cc0000" if pct > 20 else "#aa6600" if pct > 5 else "#006600"
        self._mort_val.setText(f"<span style='color:{color};'>{pct:.1f}%</span>")
        self._mort_val.setTextFormat(Qt.TextFormat.RichText)
