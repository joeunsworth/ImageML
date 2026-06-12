"""
LabelEditorDialog — edit the benthic-cover class set (names + colours).

Returns an ordered list of {"name","color"} dicts. Order matters: it sets the
palette order and the column order in cover.csv.
"""
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QListWidget, QListWidgetItem,
    QPushButton, QInputDialog, QColorDialog, QMessageBox, QDialogButtonBox,
)
from PyQt6.QtGui import QPixmap, QIcon, QColor
from PyQt6.QtCore import QSize

# Colours assigned to newly-added classes, cycled in order
_PALETTE = [
    "#e06666", "#e69138", "#f1c232", "#6aa84f", "#45818e",
    "#3d85c6", "#674ea7", "#a64d79", "#999999", "#000000",
]


class LabelEditorDialog(QDialog):
    def __init__(self, labels: list[dict], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Edit Benthic Cover Classes")
        self.setMinimumWidth(360)
        self.setMinimumHeight(360)

        self._labels = [dict(l) for l in labels]

        layout = QVBoxLayout(self)

        self._list = QListWidget()
        self._list.setIconSize(QSize(18, 18))
        layout.addWidget(self._list)

        # Edit buttons
        btn_row = QHBoxLayout()
        for text, slot in (
            ("Add",     self._add),
            ("Rename",  self._rename),
            ("Colour…", self._change_color),
            ("Remove",  self._remove),
        ):
            b = QPushButton(text)
            b.clicked.connect(slot)
            btn_row.addWidget(b)
        layout.addLayout(btn_row)

        # Reorder buttons
        order_row = QHBoxLayout()
        up = QPushButton("↑ Move up");   up.clicked.connect(lambda: self._move(-1))
        dn = QPushButton("↓ Move down"); dn.clicked.connect(lambda: self._move(+1))
        order_row.addWidget(up)
        order_row.addWidget(dn)
        layout.addLayout(order_row)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._refresh()

    # ── Rendering ─────────────────────────────────────────────────────

    def _refresh(self, select: int | None = None):
        self._list.clear()
        for lbl in self._labels:
            pm = QPixmap(18, 18)
            pm.fill(QColor(lbl["color"]))
            item = QListWidgetItem(QIcon(pm), lbl["name"])
            self._list.addItem(item)
        if select is not None and 0 <= select < self._list.count():
            self._list.setCurrentRow(select)

    def _current(self) -> int:
        return self._list.currentRow()

    # ── Actions ───────────────────────────────────────────────────────

    def _add(self):
        name, ok = QInputDialog.getText(self, "Add class", "Class name:")
        name = name.strip()
        if not ok or not name:
            return
        if any(l["name"] == name for l in self._labels):
            QMessageBox.warning(self, "Duplicate", f"A class named “{name}” already exists.")
            return
        color = _PALETTE[len(self._labels) % len(_PALETTE)]
        self._labels.append({"name": name, "color": color})
        self._refresh(select=len(self._labels) - 1)

    def _rename(self):
        i = self._current()
        if i < 0:
            return
        name, ok = QInputDialog.getText(
            self, "Rename class", "Class name:", text=self._labels[i]["name"]
        )
        name = name.strip()
        if not ok or not name:
            return
        if any(j != i and l["name"] == name for j, l in enumerate(self._labels)):
            QMessageBox.warning(self, "Duplicate", f"A class named “{name}” already exists.")
            return
        self._labels[i]["name"] = name
        self._refresh(select=i)

    def _change_color(self):
        i = self._current()
        if i < 0:
            return
        chosen = QColorDialog.getColor(QColor(self._labels[i]["color"]), self, "Class colour")
        if chosen.isValid():
            self._labels[i]["color"] = chosen.name()
            self._refresh(select=i)

    def _remove(self):
        i = self._current()
        if i < 0:
            return
        if len(self._labels) <= 1:
            QMessageBox.warning(self, "Keep one", "At least one class is required.")
            return
        del self._labels[i]
        self._refresh(select=min(i, len(self._labels) - 1))

    def _move(self, delta: int):
        i = self._current()
        j = i + delta
        if i < 0 or not (0 <= j < len(self._labels)):
            return
        self._labels[i], self._labels[j] = self._labels[j], self._labels[i]
        self._refresh(select=j)

    def _on_accept(self):
        if not self._labels:
            QMessageBox.warning(self, "No classes", "Add at least one class.")
            return
        self.accept()

    def get_labels(self) -> list[dict]:
        return [dict(l) for l in self._labels]
