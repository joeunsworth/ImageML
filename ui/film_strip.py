"""
FilmStripWidget — horizontal thumbnail strip that replaces the plain nav bar.

Each image in the batch gets a small thumbnail.  Badge states:

  No badge            — not yet processed
  Orange ⚡            — auto-processed by ML model, pending user review
  Green  ✓            — approved (manually labeled)
  Teal   ✓            — approved after ML auto-processing
"""
import cv2
import numpy as np

from PyQt6.QtWidgets import (
    QWidget, QScrollArea, QHBoxLayout, QVBoxLayout, QLabel, QPushButton, QFrame,
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QPixmap, QImage, QColor, QPainter, QFont

THUMB_W      = 76
THUMB_H      = 50
ITEM_W       = THUMB_W + 10   # fixed width of each ThumbnailItem widget
ITEM_SPACING = 4
STRIP_HEIGHT = 90             # total height of the strip


def _make_thumbnail(image_bgr: np.ndarray) -> QPixmap:
    small = cv2.resize(image_bgr, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA)
    rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    qimg  = QImage(rgb.data, THUMB_W, THUMB_H, THUMB_W * 3, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg).copy()   # .copy() detaches from the numpy buffer


class ThumbnailItem(QWidget):
    """Single thumbnail cell inside the film strip.

    Badge states
    ------------
    No badge             — not yet processed
    Orange ⚡            — auto-processed by ML model, pending user review
    Green  ✓             — approved (manually labeled)
    Teal   ✓             — approved after ML auto-processing
    """

    clicked = pyqtSignal(int)   # emits this item's index

    _STYLE_NORMAL        = ("ThumbnailItem { background:#2c2c2c; border:2px solid transparent;"
                             " border-radius:4px; }")
    _STYLE_CURRENT       = ("ThumbnailItem { background:#1a4c7a; border:2px solid #4a9cca;"
                             " border-radius:4px; }")
    _STYLE_APPROVED      = ("ThumbnailItem { background:#1a3a1a; border:2px solid #2a6a2a;"
                             " border-radius:4px; }")
    _STYLE_AUTO_APPROVED = ("ThumbnailItem { background:#0e2e2e; border:2px solid #1a7a7a;"
                             " border-radius:4px; }")
    _STYLE_AUTO_PENDING  = ("ThumbnailItem { background:#2e1e0a; border:2px solid #b06020;"
                             " border-radius:4px; }")

    def __init__(self, index: int, pixmap: QPixmap, filename: str, parent=None):
        super().__init__(parent)
        self._index          = index
        self._current        = False
        self._approved       = False
        self._auto_processed = False
        self._base_pm        = pixmap

        self.setFixedSize(ITEM_W, STRIP_HEIGHT - 8)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        vlay = QVBoxLayout(self)
        vlay.setContentsMargins(3, 3, 3, 2)
        vlay.setSpacing(2)

        self._img_lbl = QLabel()
        self._img_lbl.setFixedSize(THUMB_W, THUMB_H)
        self._img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._img_lbl.setStyleSheet("background: transparent;")
        self._img_lbl.setPixmap(pixmap)
        vlay.addWidget(self._img_lbl)

        short = filename if len(filename) <= 13 else filename[:10] + "…"
        name_lbl = QLabel(short)
        name_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        name_lbl.setStyleSheet("color:#aaa; font-size:9px; background:transparent;")
        name_lbl.setFixedWidth(THUMB_W + 2)
        vlay.addWidget(name_lbl)

        self._refresh_style()

    # ── Public API ────────────────────────────────────────────────────

    def set_current(self, val: bool):
        self._current = val
        self._refresh_style()

    def set_approved(self, val: bool):
        self._approved = val
        self._draw_badge()
        self._refresh_style()

    def set_auto_processed(self, val: bool):
        self._auto_processed = val
        self._draw_badge()
        self._refresh_style()

    # ── Internals ─────────────────────────────────────────────────────

    def _draw_badge(self):
        """Overlay a badge on the thumbnail reflecting the current state."""
        if not self._approved and not self._auto_processed:
            self._img_lbl.setPixmap(self._base_pm)
            return

        pm = self._base_pm.copy()
        p  = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = 9

        if self._approved:
            # Green ✓ for manually labeled; teal ✓ for auto+approved
            color = QColor(0, 140, 140, 220) if self._auto_processed else QColor(0, 160, 0, 220)
            p.setBrush(color)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(pm.width() - r * 2 - 2, 2, r * 2, r * 2)
            p.setPen(QColor(255, 255, 255))
            f = QFont(); f.setPixelSize(11); f.setBold(True)
            p.setFont(f)
            p.drawText(pm.width() - r * 2, r + 5, "✓")
        else:
            # Orange ⚡ for auto-processed pending review
            p.setBrush(QColor(200, 110, 0, 220))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(pm.width() - r * 2 - 2, 2, r * 2, r * 2)
            p.setPen(QColor(255, 255, 255))
            f = QFont(); f.setPixelSize(10); f.setBold(True)
            p.setFont(f)
            p.drawText(pm.width() - r * 2, r + 4, "⚡")

        p.end()
        self._img_lbl.setPixmap(pm)

    def _refresh_style(self):
        if self._current:
            self.setStyleSheet(self._STYLE_CURRENT)
        elif self._approved and self._auto_processed:
            self.setStyleSheet(self._STYLE_AUTO_APPROVED)
        elif self._approved:
            self.setStyleSheet(self._STYLE_APPROVED)
        elif self._auto_processed:
            self.setStyleSheet(self._STYLE_AUTO_PENDING)
        else:
            self.setStyleSheet(self._STYLE_NORMAL)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self._index)
        super().mousePressEvent(event)


class FilmStripWidget(QWidget):
    """
    Horizontal scrollable row of image thumbnails.

    Signals
    -------
    image_selected(int)   Emitted when the user clicks a thumbnail or the ◀/▶ buttons.
    """

    image_selected = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(STRIP_HEIGHT)
        self._items:         list[ThumbnailItem] = []
        self._current_index: int = -1

        outer = QHBoxLayout(self)
        outer.setContentsMargins(4, 2, 4, 2)
        outer.setSpacing(4)

        # ◀ button
        self._prev_btn = QPushButton("◀")
        self._prev_btn.setFixedSize(26, 26)
        self._prev_btn.setEnabled(False)
        self._prev_btn.setToolTip("Previous image  (⌘ ←)")
        outer.addWidget(self._prev_btn, alignment=Qt.AlignmentFlag.AlignVCenter)

        # Scrollable thumbnail area
        self._scroll = QScrollArea()
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setWidgetResizable(False)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)

        self._container = QWidget()
        self._hlay = QHBoxLayout(self._container)
        self._hlay.setContentsMargins(2, 0, 2, 0)
        self._hlay.setSpacing(ITEM_SPACING)
        self._scroll.setWidget(self._container)
        outer.addWidget(self._scroll, 1)

        # ▶ button
        self._next_btn = QPushButton("▶")
        self._next_btn.setFixedSize(26, 26)
        self._next_btn.setEnabled(False)
        self._next_btn.setToolTip("Next image  (⌘ →)")
        outer.addWidget(self._next_btn, alignment=Qt.AlignmentFlag.AlignVCenter)

        # "3 / 12" counter
        self._counter_lbl = QLabel("")
        self._counter_lbl.setFixedWidth(60)
        self._counter_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._counter_lbl.setStyleSheet("color:#888; font-size:11px;")
        outer.addWidget(self._counter_lbl)

        self._prev_btn.clicked.connect(self._on_prev)
        self._next_btn.clicked.connect(self._on_next)

    # ── Public API ────────────────────────────────────────────────────

    def load_batch(self, states):
        """Populate the strip from a list of ImageState objects."""
        while self._hlay.count():
            w = self._hlay.takeAt(0).widget()
            if w:
                w.deleteLater()
        self._items.clear()

        for i, state in enumerate(states):
            pm    = _make_thumbnail(state.image_bgr)
            thumb = ThumbnailItem(i, pm, state.image_path.name)
            thumb.set_approved(state.approved)
            thumb.set_auto_processed(state.is_auto_processed)
            thumb.clicked.connect(self.image_selected.emit)
            self._hlay.addWidget(thumb)
            self._items.append(thumb)

        n       = len(self._items)
        total_w = n * ITEM_W + max(0, n - 1) * ITEM_SPACING + 4
        self._container.setFixedSize(max(total_w, 1), STRIP_HEIGHT - 10)

    def set_current(self, index: int):
        """Highlight the thumbnail at *index* and scroll it into view."""
        for i, item in enumerate(self._items):
            item.set_current(i == index)
        self._current_index = index
        n = len(self._items)
        self._counter_lbl.setText(f"{index + 1} / {n}" if n > 0 else "")
        self._prev_btn.setEnabled(index > 0)
        self._next_btn.setEnabled(index < n - 1)
        if 0 <= index < len(self._items):
            self._scroll.ensureWidgetVisible(self._items[index])

    def update_item(self, index: int, approved: bool, auto_processed: bool = False):
        """Refresh the badge on a single thumbnail."""
        if 0 <= index < len(self._items):
            self._items[index].set_auto_processed(auto_processed)
            self._items[index].set_approved(approved)

    # ── Private ───────────────────────────────────────────────────────

    def _on_prev(self):
        if self._current_index > 0:
            self.image_selected.emit(self._current_index - 1)

    def _on_next(self):
        if self._current_index < len(self._items) - 1:
            self.image_selected.emit(self._current_index + 1)
