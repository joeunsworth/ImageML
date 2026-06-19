import math
import numpy as np
import cv2

from PyQt6.QtWidgets import (
    QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, QGraphicsEllipseItem,
    QGraphicsLineItem, QGraphicsSimpleTextItem, QGraphicsRectItem, QLabel,
)
from PyQt6.QtCore import Qt, QPointF, QLineF, pyqtSignal, QRectF, QEvent
from PyQt6.QtGui import QPixmap, QImage, QColor, QPen, QBrush, QPainter, QCursor, QFont

# Tool mode constants
TOOL_NONE = "none"
TOOL_SAM_POS = "sam_pos"
TOOL_SAM_NEG = "sam_neg"
TOOL_BRUSH_ADD = "brush_add"
TOOL_BRUSH_ERASE = "brush_erase"
TOOL_BRUSH_DEAD = "brush_dead"
TOOL_BRUSH_ALIVE = "brush_alive"
TOOL_MEASURE = "measure"
TOOL_COVER = "cover"          # assign the active class label to cover points

# Scale reference modes
SCALE_RING = "ring"
SCALE_LINE = "line"

_BRUSH_TOOLS = {TOOL_BRUSH_ADD, TOOL_BRUSH_ERASE, TOOL_BRUSH_DEAD, TOOL_BRUSH_ALIVE}

HANDLE_RADIUS = 14
HANDLE_HIT_RADIUS = 24

# Magnifier loupe shown while dragging a scale handle
LOUPE_SIZE = 130   # on-screen size of the square loupe, in pixels
LOUPE_MAG  = 5     # magnification factor (source region = LOUPE_SIZE / LOUPE_MAG)

# Auto-classified cover points below this confidence are flagged for review
LOW_CONF = 0.70

# Keyboard shortcuts: key → tool constant
_KEY_TOOLS = {
    Qt.Key.Key_W: TOOL_SAM_POS,
    Qt.Key.Key_A: TOOL_SAM_NEG,
    Qt.Key.Key_S: TOOL_BRUSH_ADD,
    Qt.Key.Key_D: TOOL_BRUSH_ERASE,
    Qt.Key.Key_E: TOOL_BRUSH_DEAD,
    Qt.Key.Key_R: TOOL_BRUSH_ALIVE,
    Qt.Key.Key_M: TOOL_MEASURE,
}


class ImageCanvas(QGraphicsView):
    scale_changed        = pyqtSignal(float, float, float)  # cx, cy, radius (image coords)
    scale_line_changed   = pyqtSignal(float, float, float, float)  # x1, y1, x2, y2
    mask_changed         = pyqtSignal()                     # mask painted (on mouse release)
    painting_started     = pyqtSignal()                     # brush first touched (for undo)
    handle_drag_started  = pyqtSignal()                     # scale handle pressed (for undo)
    sam_point_added      = pyqtSignal(int, int, int)        # x, y, label
    zoom_changed         = pyqtSignal(float)                # zoom % of fit-to-view
    tool_requested       = pyqtSignal(str)                  # keyboard shortcut requested tool change
    brush_size_changed   = pyqtSignal(int)                  # [ / ] adjusted brush size
    cover_changed        = pyqtSignal()                     # a cover point's label changed
    cover_aoi_changed    = pyqtSignal(object)               # drawn AOI shape dict (or None)
    cover_focus_changed  = pyqtSignal(int, int)             # focused index, total (idx -1 = done)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        # AnchorUnderMouse for scroll-wheel zoom; overridden temporarily for programmatic zoom
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(QBrush(QColor(40, 40, 40)))
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.grabGesture(Qt.GestureType.PinchGesture)

        # Scene items
        self._bg_item:          QGraphicsPixmapItem | None = None
        self._mask_item:        QGraphicsPixmapItem | None = None
        self._scale_circle_item:QGraphicsEllipseItem | None = None
        self._handle_center:    QGraphicsEllipseItem | None = None
        self._handle_edge_r:    QGraphicsEllipseItem | None = None
        self._handle_edge_l:    QGraphicsEllipseItem | None = None
        self._brush_cursor:     QGraphicsEllipseItem | None = None
        self._sam_point_items:  list[QGraphicsEllipseItem] = []

        # Image & mask data
        self._image_bgr:       np.ndarray | None = None
        self._img_h = 0
        self._img_w = 0
        self._mask_footprint:  np.ndarray | None = None
        self._mask_dead:       np.ndarray | None = None
        self._overlay_visible  = True

        # Scale state (image pixel coords)
        self._scale_mode = SCALE_RING
        self._scale_cx = 0.0
        self._scale_cy = 0.0
        self._scale_r  = 0.0
        # Line scale endpoints
        self._line_x1 = 0.0
        self._line_y1 = 0.0
        self._line_x2 = 0.0
        self._line_y2 = 0.0

        # Line scale scene items
        self._scale_line_item: QGraphicsLineItem | None = None
        self._handle_line1:    QGraphicsEllipseItem | None = None
        self._handle_line2:    QGraphicsEllipseItem | None = None

        # Auto-zoom-to-scale: when on, the view re-fits the scale (with a
        # buffer) after a scale handle is moved. Enabled by default.
        self._auto_zoom_scale = True
        self._autozoom_buffer = 0.10   # fraction of the scale's size, per side

        # Benthic cover point-count state
        self._cover_points: list[dict] = []          # {"x","y","label"}
        self._cover_label_colors: dict = {}           # name -> "#rrggbb"
        self._cover_label_order: list[str] = []       # ordered names (for number hotkeys)
        self._cover_active_label: str | None = None
        self._cover_current: int = -1                  # point being classified (guided flow)
        self._cover_review_order: list | None = None    # review queue (low-confidence first)
        self._cover_review_ptr: int = 0
        self._cover_zoom_frac: float = 0.06            # half-window as fraction of image (classify zoom)
        self._cover_items: list = []                   # ring items per point
        self._cover_aoi: dict | None = None            # drawn AOI shape
        self._aoi_item = None                          # AOI overlay item
        self._aoi_draw_shape: str | None = None        # "rect"/"circle" while drawing
        self._aoi_draw_start: QPointF | None = None

        # Magnifier loupe (child of the viewport so it draws over the scene)
        self._loupe = QLabel(self.viewport())
        self._loupe.setFixedSize(LOUPE_SIZE, LOUPE_SIZE)
        self._loupe.setStyleSheet(
            "border: 2px solid #00dcff; background: #000;"
        )
        self._loupe.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._loupe.hide()

        # Ruler / measurement tool state
        self._px_per_mm = 0.0
        self._measure_start: QPointF | None = None
        self._measuring     = False
        self._measure_line_item:  QGraphicsLineItem | None = None
        self._measure_label_item: QGraphicsSimpleTextItem | None = None
        self._measure_label_bg:   QGraphicsRectItem | None = None

        # Tool state
        self._tool       = TOOL_NONE
        self._brush_size = 30

        # Edge-handle angles (radians, measured from centre of scale circle)
        self._edge_r_angle = 0.0         # starts at 3 o'clock
        self._edge_l_angle = math.pi     # starts at 9 o'clock

        # Interaction state
        self._painting        = False
        self._last_paint_pos: tuple[int, int] | None = None
        self._panning         = False
        self._pan_start       = None
        self._space_held      = False
        self._dragging_handle:  str | None = None
        self._drag_offset       = QPointF(0, 0)
        self._drag_anchor_pt    = QPointF(0, 0)   # fixed scene pos of opposite edge handle

        # Zoom tracking
        self._fit_scale = 1.0

        # Overlay state before space-bar peek
        self._overlay_before_space = True

    # ── Public interface ───────────────────────────────────────────────

    def load_image(self, image_bgr: np.ndarray):
        self._image_bgr = image_bgr
        self._img_h, self._img_w = image_bgr.shape[:2]
        self._mask_footprint = None
        self._mask_dead      = None
        self._dragging_handle = None
        self._painting        = False

        self._scene.clear()
        self._sam_point_items.clear()
        self._brush_cursor = None   # cleared by scene.clear(); rebuilt below
        # Cover items live in the scene, so scene.clear() removed them
        self._cover_items = []
        self._cover_current = -1
        self._cover_review_order = None
        self._aoi_item = None
        self._aoi_draw_shape = None
        self._aoi_draw_start = None

        # Background
        self._bg_item = self._scene.addPixmap(self._bgr_to_pixmap(image_bgr))
        self._bg_item.setZValue(0)

        # Mask overlay
        blank = QPixmap(self._img_w, self._img_h)
        blank.fill(QColor(0, 0, 0, 0))
        self._mask_item = self._scene.addPixmap(blank)
        self._mask_item.setZValue(5)
        self._mask_item.setVisible(self._overlay_visible)

        # Scale circle
        self._scale_circle_item = QGraphicsEllipseItem()
        self._scale_circle_item.setZValue(15)
        pen = QPen(QColor(0, 220, 255), 3)
        pen.setCosmetic(True)
        self._scale_circle_item.setPen(pen)
        self._scale_circle_item.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        self._scene.addItem(self._scale_circle_item)

        # Handles
        pen2 = QPen(QColor(0, 0, 0), 1.5)
        pen2.setCosmetic(True)
        r = HANDLE_RADIUS

        self._handle_center = QGraphicsEllipseItem(-r, -r, r*2, r*2)
        self._handle_center.setZValue(20)
        self._handle_center.setBrush(QBrush(QColor(255, 220, 0)))
        self._handle_center.setPen(pen2)
        self._scene.addItem(self._handle_center)

        for attr in ("_handle_edge_r", "_handle_edge_l"):
            h = QGraphicsEllipseItem(-r, -r, r*2, r*2)
            h.setZValue(20)
            h.setBrush(QBrush(QColor(255, 140, 0)))
            h.setPen(pen2)
            self._scene.addItem(h)
            setattr(self, attr, h)

        # Line scale: line + two endpoint handles (hidden unless in line mode)
        line_pen = QPen(QColor(0, 220, 255), 3)
        line_pen.setCosmetic(True)
        self._scale_line_item = QGraphicsLineItem()
        self._scale_line_item.setZValue(15)
        self._scale_line_item.setPen(line_pen)
        self._scene.addItem(self._scale_line_item)

        for attr in ("_handle_line1", "_handle_line2"):
            h = QGraphicsEllipseItem(-r, -r, r*2, r*2)
            h.setZValue(20)
            h.setBrush(QBrush(QColor(255, 140, 0)))
            h.setPen(pen2)
            self._scene.addItem(h)
            setattr(self, attr, h)

        # Measurement (ruler) tool: line + text label with background (hidden by default)
        meas_pen = QPen(QColor(255, 230, 0), 2)
        meas_pen.setCosmetic(True)
        meas_pen.setStyle(Qt.PenStyle.DashLine)
        self._measure_line_item = QGraphicsLineItem()
        self._measure_line_item.setZValue(40)
        self._measure_line_item.setPen(meas_pen)
        self._measure_line_item.setVisible(False)
        self._scene.addItem(self._measure_line_item)

        self._measure_label_bg = QGraphicsRectItem()
        self._measure_label_bg.setZValue(40)
        self._measure_label_bg.setBrush(QBrush(QColor(0, 0, 0, 180)))
        self._measure_label_bg.setPen(QPen(Qt.PenStyle.NoPen))
        self._measure_label_bg.setVisible(False)
        self._scene.addItem(self._measure_label_bg)

        self._measure_label_item = QGraphicsSimpleTextItem()
        self._measure_label_item.setZValue(41)
        self._measure_label_item.setBrush(QBrush(QColor(255, 255, 0)))
        self._measure_label_item.setVisible(False)
        # Keep label readable at any zoom
        self._measure_label_item.setFlag(
            QGraphicsSimpleTextItem.GraphicsItemFlag.ItemIgnoresTransformations, True
        )
        self._measure_label_bg.setFlag(
            QGraphicsRectItem.GraphicsItemFlag.ItemIgnoresTransformations, True
        )
        self._scene.addItem(self._measure_label_item)

        # Brush cursor circle (always present but hidden until needed)
        self._brush_cursor = QGraphicsEllipseItem()
        self._brush_cursor.setZValue(50)
        cur_pen = QPen(QColor(255, 255, 255))
        cur_pen.setStyle(Qt.PenStyle.DashLine)
        cur_pen.setCosmetic(True)
        self._brush_cursor.setPen(cur_pen)
        self._brush_cursor.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        self._brush_cursor.setVisible(False)
        self._scene.addItem(self._brush_cursor)

        self._scene.setSceneRect(0, 0, self._img_w, self._img_h)
        self._scale_cx = self._img_w / 2
        self._scale_cy = self._img_h / 2
        self._scale_r  = min(self._img_w, self._img_h) * 0.3
        # Default line endpoints: a horizontal span across the image centre
        self._line_x1 = self._img_w * 0.35
        self._line_y1 = self._img_h / 2
        self._line_x2 = self._img_w * 0.65
        self._line_y2 = self._img_h / 2
        # Measurement state resets per image
        self._measure_start = None
        self._measuring     = False
        self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._fit_scale = self.transform().m11()
        self._update_scale_visual()
        self._emit_zoom()

    def set_scale_mode(self, mode: str):
        """Switch between ring and line scale references."""
        self._scale_mode = mode if mode in (SCALE_RING, SCALE_LINE) else SCALE_RING
        self._update_scale_visual()

    def get_scale_mode(self) -> str:
        return self._scale_mode

    def set_scale_circle(self, cx: float, cy: float, r: float):
        self._scale_cx     = cx
        self._scale_cy     = cy
        self._scale_r      = max(r, 10.0)
        self._edge_r_angle = 0.0
        self._edge_l_angle = math.pi
        self._update_scale_visual()

    def get_scale_circle(self) -> tuple[float, float, float]:
        return self._scale_cx, self._scale_cy, self._scale_r

    def set_scale_line(self, x1: float, y1: float, x2: float, y2: float):
        self._line_x1, self._line_y1 = x1, y1
        self._line_x2, self._line_y2 = x2, y2
        self._update_scale_visual()

    def get_scale_line(self) -> tuple[float, float, float, float]:
        return self._line_x1, self._line_y1, self._line_x2, self._line_y2

    def set_px_per_mm(self, px_per_mm: float):
        """Scale factor used by the ruler tool to convert pixels → mm."""
        self._px_per_mm = max(0.0, px_per_mm)

    def set_auto_zoom_scale(self, enabled: bool):
        """Toggle auto-zoom-to-scale. Enabling it zooms to the scale immediately."""
        self._auto_zoom_scale = enabled
        if enabled and self._img_w > 0:
            self.zoom_to_scale()

    def set_autozoom_buffer(self, fraction: float):
        """Set the margin (fraction of the scale's size) used by auto-zoom."""
        self._autozoom_buffer = max(0.0, fraction)
        if self._auto_zoom_scale and self._img_w > 0:
            self.zoom_to_scale()

    def zoom_to_scale(self, buffer: float | None = None):
        """
        Fit the view to the current scale reference with a margin of *buffer*
        (fraction of the scale's size) on every side. Works for both ring and
        line modes; does not alter the fit-to-image reference used by 100% zoom.
        """
        if self._img_w == 0:
            return
        if buffer is None:
            buffer = self._autozoom_buffer

        if self._scale_mode == SCALE_LINE:
            cx = (self._line_x1 + self._line_x2) / 2.0
            cy = (self._line_y1 + self._line_y2) / 2.0
            span = math.hypot(self._line_x2 - self._line_x1,
                              self._line_y2 - self._line_y1)
        else:
            cx, cy = self._scale_cx, self._scale_cy
            span = 2.0 * self._scale_r

        if span <= 0:
            return

        # Square region centred on the scale, side = span × (1 + 2·buffer).
        half = (span / 2.0) * (1.0 + 2.0 * buffer)
        rect = QRectF(cx - half, cy - half, half * 2.0, half * 2.0)
        self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)
        self._emit_zoom()

    def set_mask(self, footprint: np.ndarray | None, dead: np.ndarray | None):
        self._mask_footprint = footprint.astype(bool) if footprint is not None else None
        self._mask_dead      = dead.astype(bool)      if dead      is not None else None
        self._redraw_mask_overlay()

    def get_mask(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        return self._mask_footprint, self._mask_dead

    def clear_mask(self):
        self._mask_footprint = None
        self._mask_dead      = None
        self._redraw_mask_overlay()

    def set_tool(self, tool: str):
        # Leaving the ruler tool clears any on-screen measurement
        if self._tool == TOOL_MEASURE and tool != TOOL_MEASURE:
            self._hide_measure()
        self._tool = tool
        if tool in _BRUSH_TOOLS:
            self.setCursor(QCursor(Qt.CursorShape.BlankCursor))
        elif tool in (TOOL_SAM_POS, TOOL_SAM_NEG, TOOL_MEASURE, TOOL_COVER):
            self.setCursor(QCursor(Qt.CursorShape.CrossCursor))
            if self._brush_cursor:
                self._brush_cursor.setVisible(False)
        else:
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))
            if self._brush_cursor:
                self._brush_cursor.setVisible(False)

    def set_brush_size(self, size: int):
        self._brush_size = max(1, size)

    def set_overlay_visible(self, visible: bool):
        self._overlay_visible = visible
        if self._mask_item:
            self._mask_item.setVisible(visible)

    def add_sam_point_visual(self, x: int, y: int, label: int):
        color = QColor(0, 200, 0) if label == 1 else QColor(200, 0, 0)
        s = 10
        item = QGraphicsEllipseItem(x - s/2, y - s/2, s, s)
        item.setZValue(25)
        item.setBrush(QBrush(color))
        pen = QPen(QColor(255, 255, 255), 1.5)
        pen.setCosmetic(True)
        item.setPen(pen)
        self._scene.addItem(item)
        self._sam_point_items.append(item)

    def clear_sam_points(self):
        for item in self._sam_point_items:
            self._scene.removeItem(item)
        self._sam_point_items.clear()

    def update_scale_label(self, diameter_mm: float):
        pass  # reserved

    # ── Zoom ──────────────────────────────────────────────────────────

    def get_zoom(self) -> float:
        if self._fit_scale <= 0:
            return 100.0
        return self.transform().m11() / self._fit_scale * 100.0

    def set_zoom(self, pct: float):
        """Programmatic zoom — keeps the current viewport centre fixed in scene space."""
        if self._fit_scale <= 0 or self._img_w == 0:
            return
        target  = self._fit_scale * pct / 100.0
        current = self.transform().m11()
        if current <= 0:
            return

        # 1. Remember which scene point is currently at the viewport centre.
        scene_center = self.mapToScene(self.viewport().rect().center())

        # 2. Scale with no automatic anchor so Qt doesn't interfere.
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.scale(target / current, target / current)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)

        # 3. Scroll so that saved scene point is back at the viewport centre.
        self.centerOn(scene_center)

        self._emit_zoom()

    def fit_view(self):
        if self._img_w > 0:
            self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
            self._fit_scale = self.transform().m11()
            self._emit_zoom()

    def _emit_zoom(self):
        self.zoom_changed.emit(self.get_zoom())

    # ── Handle hit testing ────────────────────────────────────────────

    def _hit_handle(self, scene_pos: QPointF) -> str | None:
        if self._handle_center is None:
            return None
        view_scale = self.transform().m11()
        hit_r = HANDLE_HIT_RADIUS / view_scale if view_scale > 0 else HANDLE_HIT_RADIUS

        def dist(item):
            p = item.pos()
            return math.hypot(scene_pos.x() - p.x(), scene_pos.y() - p.y())

        if self._scale_mode == SCALE_LINE:
            if self._handle_line1 and dist(self._handle_line1) <= hit_r:
                return "line1"
            if self._handle_line2 and dist(self._handle_line2) <= hit_r:
                return "line2"
            return None

        if dist(self._handle_center) <= hit_r:
            return "center"
        if self._handle_edge_r and dist(self._handle_edge_r) <= hit_r:
            return "edge_r"
        if self._handle_edge_l and dist(self._handle_edge_l) <= hit_r:
            return "edge_l"
        return None

    # ── Visual updates ────────────────────────────────────────────────

    def _update_scale_visual(self):
        if self._scale_circle_item is None:
            return

        ring = self._scale_mode == SCALE_RING

        # Show only the items for the active scale mode
        self._scale_circle_item.setVisible(ring)
        if self._handle_center: self._handle_center.setVisible(ring)
        if self._handle_edge_r: self._handle_edge_r.setVisible(ring)
        if self._handle_edge_l: self._handle_edge_l.setVisible(ring)
        if self._scale_line_item: self._scale_line_item.setVisible(not ring)
        if self._handle_line1:    self._handle_line1.setVisible(not ring)
        if self._handle_line2:    self._handle_line2.setVisible(not ring)

        if ring:
            r = self._scale_r
            self._scale_circle_item.setRect(
                QRectF(self._scale_cx - r, self._scale_cy - r, r*2, r*2)
            )
            if self._handle_center:
                self._handle_center.setPos(self._scale_cx, self._scale_cy)
            if self._handle_edge_r:
                self._handle_edge_r.setPos(
                    self._scale_cx + self._scale_r * math.cos(self._edge_r_angle),
                    self._scale_cy + self._scale_r * math.sin(self._edge_r_angle),
                )
            if self._handle_edge_l:
                self._handle_edge_l.setPos(
                    self._scale_cx + self._scale_r * math.cos(self._edge_l_angle),
                    self._scale_cy + self._scale_r * math.sin(self._edge_l_angle),
                )
        else:
            self._scale_line_item.setLine(
                self._line_x1, self._line_y1, self._line_x2, self._line_y2
            )
            if self._handle_line1:
                self._handle_line1.setPos(self._line_x1, self._line_y1)
            if self._handle_line2:
                self._handle_line2.setPos(self._line_x2, self._line_y2)

    def _redraw_mask_overlay(self):
        if self._mask_item is None:
            return
        if self._mask_footprint is None:
            blank = QPixmap(max(1, self._img_w), max(1, self._img_h))
            blank.fill(QColor(0, 0, 0, 0))
            self._mask_item.setPixmap(blank)
            return

        rgba = np.zeros((self._img_h, self._img_w, 4), dtype=np.uint8)
        alive = self._mask_footprint.copy()
        if self._mask_dead is not None:
            dead  = self._mask_footprint & self._mask_dead
            alive = self._mask_footprint & ~self._mask_dead
            rgba[dead]  = [200, 0, 0, 110]
        rgba[alive] = [0, 200, 0, 110]

        qimg = QImage(rgba.data, self._img_w, self._img_h,
                      self._img_w * 4, QImage.Format.Format_RGBA8888)
        self._mask_item.setPixmap(QPixmap.fromImage(qimg))
        self._mask_item.setVisible(self._overlay_visible)

    def _update_brush_cursor(self, scene_pos: QPointF):
        if self._brush_cursor is None or self._tool not in _BRUSH_TOOLS:
            return
        r = self._brush_size
        self._brush_cursor.setRect(scene_pos.x() - r, scene_pos.y() - r, r*2, r*2)
        self._brush_cursor.setVisible(True)

    # ── Key events ────────────────────────────────────────────────────

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_held = True
            # Peek at the raw image while panning: hide overlay until Space released
            self._overlay_before_space = self._overlay_visible
            self.set_overlay_visible(False)
            self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))
        elif not event.isAutoRepeat():
            # Number keys 1–9 classify the focused cover point as the Nth class
            if (Qt.Key.Key_1 <= key <= Qt.Key.Key_9
                    and 0 <= self._cover_current < len(self._cover_points)):
                d = key - Qt.Key.Key_0
                if d <= len(self._cover_label_order):
                    self.classify_current(self._cover_label_order[d - 1])
                    super().keyPressEvent(event)
                    return
            if key in _KEY_TOOLS:
                self.tool_requested.emit(_KEY_TOOLS[key])
            elif key == Qt.Key.Key_BracketLeft:
                new_size = max(2, self._brush_size - 5)
                self._brush_size = new_size
                self.brush_size_changed.emit(new_size)
            elif key == Qt.Key.Key_BracketRight:
                new_size = min(200, self._brush_size + 5)
                self._brush_size = new_size
                self.brush_size_changed.emit(new_size)
            elif key == Qt.Key.Key_F:
                self.fit_view()
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_held = False
            # Restore overlay to whatever it was before the Space peek
            self.set_overlay_visible(self._overlay_before_space)
            if not self._panning:
                self._restore_cursor()
        super().keyReleaseEvent(event)

    def _restore_cursor(self):
        if self._tool in _BRUSH_TOOLS:
            self.setCursor(QCursor(Qt.CursorShape.BlankCursor))
        elif self._tool in (TOOL_SAM_POS, TOOL_SAM_NEG, TOOL_MEASURE, TOOL_COVER):
            self.setCursor(QCursor(Qt.CursorShape.CrossCursor))
        else:
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))

    # ── Qt events ─────────────────────────────────────────────────────

    def event(self, event):
        if event.type() == QEvent.Type.Gesture:
            pinch = event.gesture(Qt.GestureType.PinchGesture)
            if pinch is not None:
                factor = pinch.scaleFactor()
                if factor and abs(factor - 1.0) > 0.0005:
                    # Reuse set_zoom (known-good for slider) so both code paths
                    # share the same NoAnchor + centerOn logic.
                    self.set_zoom(self.get_zoom() * factor)
            event.accept()
            return True
        return super().event(event)

    def wheelEvent(self, event):
        ctrl = event.modifiers() & Qt.KeyboardModifier.ControlModifier
        if ctrl:
            # Cmd/Ctrl + scroll → adjust brush size
            delta = event.angleDelta().y()
            step  = max(1, self._brush_size // 10)
            if delta > 0:
                new_size = min(200, self._brush_size + step)
            else:
                new_size = max(2, self._brush_size - step)
            self._brush_size = new_size
            self.brush_size_changed.emit(new_size)
            self._update_brush_cursor(self.mapToScene(event.position().toPoint()))
            event.accept()
            return

        # Plain scroll → zoom under the cursor
        factor   = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        scene_pt = self.mapToScene(event.position().toPoint())
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.scale(factor, factor)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        new_vp = self.mapFromScene(scene_pt)
        delta  = event.position().toPoint() - new_vp
        self.horizontalScrollBar().setValue(
            self.horizontalScrollBar().value() - delta.x()
        )
        self.verticalScrollBar().setValue(
            self.verticalScrollBar().value() - delta.y()
        )
        self._emit_zoom()

    def leaveEvent(self, event):
        if self._brush_cursor:
            self._brush_cursor.setVisible(False)
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        btn     = event.button()
        is_left = btn == Qt.MouseButton.LeftButton

        if btn == Qt.MouseButton.MiddleButton or (is_left and self._space_held):
            self._panning   = True
            self._pan_start = event.position().toPoint()
            self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
            return

        if not is_left:
            return

        scene_pos = self.mapToScene(event.position().toPoint())

        # AOI drawing takes precedence over everything else
        if self._aoi_draw_shape is not None:
            self._aoi_draw_start = scene_pos
            return

        # Cover tool — click a point to focus it (then classify via the palette)
        if self._tool == TOOL_COVER:
            idx = self._nearest_cover_point(scene_pos)
            if idx is not None:
                self.focus_cover_point(idx)
            return

        # Measurement (ruler) tool — start a new measurement line
        if self._tool == TOOL_MEASURE:
            self._measuring     = True
            self._measure_start = scene_pos
            self._update_measure(scene_pos)
            return

        # Scale handle
        hit = self._hit_handle(scene_pos)
        if hit is not None:
            self.handle_drag_started.emit()   # snapshot state before the drag for undo
            self._dragging_handle = hit
            if hit == "center":
                self._drag_offset = scene_pos - self._handle_center.pos()
            elif hit == "edge_r":
                # Anchor = current scene position of the LEFT handle (stays fixed)
                self._drag_anchor_pt = QPointF(self._handle_edge_l.pos())
                self._drag_offset    = QPointF(0, 0)
            elif hit == "edge_l":
                # Anchor = current scene position of the RIGHT handle (stays fixed)
                self._drag_anchor_pt = QPointF(self._handle_edge_r.pos())
                self._drag_offset    = QPointF(0, 0)
            else:  # line1 / line2 — drag that endpoint freely
                self._drag_offset = QPointF(0, 0)
            self.setCursor(QCursor(Qt.CursorShape.SizeAllCursor))
            self._update_loupe(scene_pos, event.position())
            return

        # SAM points
        if self._tool in (TOOL_SAM_POS, TOOL_SAM_NEG):
            ix, iy = int(scene_pos.x()), int(scene_pos.y())
            label  = 1 if self._tool == TOOL_SAM_POS else 0
            self.add_sam_point_visual(ix, iy, label)
            self.sam_point_added.emit(ix, iy, label)
            return

        # Brush — emit painting_started once per press (for undo)
        if self._tool in _BRUSH_TOOLS:
            self.painting_started.emit()
            self._painting       = True
            ix, iy               = int(scene_pos.x()), int(scene_pos.y())
            self._last_paint_pos = (ix, iy)
            self._apply_brush(ix, iy)
            self._update_brush_cursor(scene_pos)
            return

    def mouseMoveEvent(self, event):
        scene_pos = self.mapToScene(event.position().toPoint())

        if self._panning and self._pan_start is not None:
            delta = event.position().toPoint() - self._pan_start
            self._pan_start = event.position().toPoint()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - delta.x()
            )
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - delta.y()
            )
            return

        # Live preview while drawing an AOI rectangle/circle
        if self._aoi_draw_shape is not None and self._aoi_draw_start is not None:
            self._cover_aoi = self._aoi_shape_from_drag(self._aoi_draw_start, scene_pos)
            self._redraw_aoi()
            return

        if self._measuring:
            self._update_measure(scene_pos)
            return

        if self._dragging_handle is not None:
            if self._dragging_handle in ("line1", "line2"):
                if self._dragging_handle == "line1":
                    self._line_x1, self._line_y1 = scene_pos.x(), scene_pos.y()
                else:
                    self._line_x2, self._line_y2 = scene_pos.x(), scene_pos.y()
                self._update_scale_visual()
                self.scale_line_changed.emit(
                    self._line_x1, self._line_y1, self._line_x2, self._line_y2
                )
                self._update_loupe(scene_pos, event.position())
                return
            if self._dragging_handle == "center":
                target = scene_pos - self._drag_offset
                self._scale_cx = target.x()
                self._scale_cy = target.y()
            else:
                # Anchored-opposite resize: the opposing handle's scene position
                # is fixed; the dragged handle follows the cursor; the centre
                # is the midpoint and the radius is half the span.
                ax = self._drag_anchor_pt.x()
                ay = self._drag_anchor_pt.y()
                mx = scene_pos.x()
                my = scene_pos.y()
                self._scale_cx = (ax + mx) / 2.0
                self._scale_cy = (ay + my) / 2.0
                self._scale_r  = max(10.0, math.hypot(mx - ax, my - ay) / 2.0)
                # Update both angles relative to the new centre
                if self._dragging_handle == "edge_r":
                    self._edge_r_angle = math.atan2(my - self._scale_cy, mx - self._scale_cx)
                    self._edge_l_angle = math.atan2(ay - self._scale_cy, ax - self._scale_cx)
                else:
                    self._edge_l_angle = math.atan2(my - self._scale_cy, mx - self._scale_cx)
                    self._edge_r_angle = math.atan2(ay - self._scale_cy, ax - self._scale_cx)
            self._update_scale_visual()
            self.scale_changed.emit(self._scale_cx, self._scale_cy, self._scale_r)
            self._update_loupe(scene_pos, event.position())
            return

        # Brush cursor always tracks mouse when a brush tool is active
        if self._tool in _BRUSH_TOOLS:
            self._update_brush_cursor(scene_pos)

        if self._painting:
            ix, iy = int(scene_pos.x()), int(scene_pos.y())
            if (ix, iy) != self._last_paint_pos:
                self._apply_brush(ix, iy)
                self._last_paint_pos = (ix, iy)

    def mouseReleaseEvent(self, event):
        if self._panning:
            self._panning   = False
            self._pan_start = None
            if not self._space_held:
                self._restore_cursor()
            else:
                self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))
            return

        # Finish drawing an AOI shape
        if self._aoi_draw_shape is not None:
            if self._aoi_draw_start is not None:
                scene_pos = self.mapToScene(event.position().toPoint())
                self._cover_aoi = self._aoi_shape_from_drag(self._aoi_draw_start, scene_pos)
                self._redraw_aoi()
                self.cover_aoi_changed.emit(self._cover_aoi)
            self._aoi_draw_shape = None
            self._aoi_draw_start = None
            self._restore_cursor()
            return

        if self._measuring:
            # Stop updating but leave the final measurement on screen
            self._measuring = False
            return

        if self._dragging_handle is not None:
            self._dragging_handle = None
            self._restore_cursor()
            self._hide_loupe()
            if self._auto_zoom_scale:
                self.zoom_to_scale()
            return

        if self._painting:
            self._painting       = False
            self._last_paint_pos = None
            self.mask_changed.emit()
            return

    # ── Ruler / measurement tool ──────────────────────────────────────

    def _update_measure(self, scene_pos: QPointF):
        """Draw/refresh the measurement line and its distance label."""
        if self._measure_start is None or self._measure_line_item is None:
            return
        x1, y1 = self._measure_start.x(), self._measure_start.y()
        x2, y2 = scene_pos.x(), scene_pos.y()
        self._measure_line_item.setLine(x1, y1, x2, y2)
        self._measure_line_item.setVisible(True)

        dist_px = math.hypot(x2 - x1, y2 - y1)
        if self._px_per_mm > 0:
            mm = dist_px / self._px_per_mm
            text = f"{mm:.1f} mm  ({mm/10:.2f} cm)" if mm >= 10 else f"{mm:.2f} mm"
        else:
            text = f"{dist_px:.0f} px  (set scale first)"

        self._measure_label_item.setText(text)
        # Position the label near the line's midpoint, in viewport-independent coords
        mid_scene = QPointF((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        mid_view  = self.mapFromScene(mid_scene)
        label_scene = self.mapToScene(mid_view.x() + 8, mid_view.y() - 22)
        self._measure_label_item.setPos(label_scene)
        self._measure_label_item.setVisible(True)

        # Background rectangle behind the (transformation-ignoring) text
        br = self._measure_label_item.boundingRect()
        self._measure_label_bg.setRect(QRectF(0, 0, br.width() + 8, br.height() + 4))
        self._measure_label_bg.setPos(self.mapToScene(mid_view.x() + 4, mid_view.y() - 24))
        self._measure_label_bg.setVisible(True)

    def _hide_measure(self):
        for item in (self._measure_line_item, self._measure_label_item, self._measure_label_bg):
            if item:
                item.setVisible(False)
        self._measure_start = None
        self._measuring     = False

    # ── Magnifier loupe ───────────────────────────────────────────────

    def _update_loupe(self, scene_pos: QPointF, view_pos: QPointF):
        """
        Render a magnified crop of the source image centred on *scene_pos*
        (the point being dragged) into the loupe, positioned above the cursor.
        """
        if self._image_bgr is None:
            return

        cx = int(round(scene_pos.x()))
        cy = int(round(scene_pos.y()))
        src = max(4, LOUPE_SIZE // LOUPE_MAG)   # source crop size in image pixels
        half = src // 2

        # Build a fixed-size crop, padding with dark grey where it runs off the image
        crop = np.full((src, src, 3), 40, dtype=np.uint8)
        x0, y0 = cx - half, cy - half
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(self._img_w, x0 + src), min(self._img_h, y0 + src)
        if sx1 > sx0 and sy1 > sy0:
            dx0, dy0 = sx0 - x0, sy0 - y0
            crop[dy0:dy0 + (sy1 - sy0), dx0:dx0 + (sx1 - sx0)] = \
                self._image_bgr[sy0:sy1, sx0:sx1]

        rgb  = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, src, src, src * 3, QImage.Format.Format_RGB888)
        pm   = QPixmap.fromImage(qimg).scaled(
            LOUPE_SIZE, LOUPE_SIZE,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.FastTransformation,   # crisp pixels for precision
        )

        # Crosshair at the loupe centre marks the exact placement point
        p = QPainter(pm)
        pen = QPen(QColor(0, 220, 255), 1)
        p.setPen(pen)
        c = LOUPE_SIZE // 2
        p.drawLine(c, c - 10, c, c + 10)
        p.drawLine(c - 10, c, c + 10, c)
        p.end()
        self._loupe.setPixmap(pm)

        # Position the loupe just above the cursor, clamped to the viewport
        vp = self.viewport().rect()
        lx = int(view_pos.x()) - LOUPE_SIZE // 2
        ly = int(view_pos.y()) - LOUPE_SIZE - 20
        if ly < 0:                              # not enough room above → go below
            ly = int(view_pos.y()) + 20
        lx = max(0, min(lx, vp.width()  - LOUPE_SIZE))
        ly = max(0, min(ly, vp.height() - LOUPE_SIZE))
        self._loupe.move(lx, ly)
        self._loupe.show()
        self._loupe.raise_()

    def _hide_loupe(self):
        self._loupe.hide()

    # ── Benthic cover ─────────────────────────────────────────────────

    def set_cover_labels(self, labels: list[dict]):
        """labels: list of {"name","color"} dicts."""
        self._cover_label_colors = {l["name"]: l["color"] for l in labels}
        self._cover_label_order = [l["name"] for l in labels]
        self._redraw_cover_points()

    def set_cover_active_label(self, name: str | None):
        self._cover_active_label = name

    def set_cover_points(self, points: list[dict]):
        self._cover_points = [dict(p) for p in points]
        self._cover_current = -1
        self._cover_review_order = None
        self._redraw_cover_points()

    def begin_review(self, order: list[int]):
        """Step through the given point indices in order (used for low-confidence review)."""
        order = [i for i in order if 0 <= i < len(self._cover_points)]
        if not order:
            return
        self._cover_review_order = order
        self._cover_review_ptr = 0
        self.focus_cover_point(order[0])

    def get_cover_points(self) -> list[dict]:
        return [dict(p) for p in self._cover_points]

    def focus_cover_point(self, idx: int):
        """Highlight point *idx* and zoom the view in close on it."""
        if not (0 <= idx < len(self._cover_points)):
            self._cover_current = -1
            self._redraw_cover_points()
            self.cover_focus_changed.emit(-1, len(self._cover_points))
            return
        self._cover_current = idx
        self._redraw_cover_points()
        self._zoom_to_cover_point(idx)
        self.cover_focus_changed.emit(idx, len(self._cover_points))

    def classify_current(self, label: str):
        """Assign *label* to the focused point, then advance to the next one."""
        if not (0 <= self._cover_current < len(self._cover_points)):
            return
        p = self._cover_points[self._cover_current]
        p["label"] = label
        p["conf"] = 1.0   # user-confirmed → no longer flagged
        self.cover_changed.emit()

        if self._cover_review_order is not None:
            # Advancing through a review queue (low-confidence first)
            self._cover_review_ptr += 1
            if self._cover_review_ptr < len(self._cover_review_order):
                self.focus_cover_point(self._cover_review_order[self._cover_review_ptr])
            else:
                self._cover_review_order = None
                self._finish_cover_sequence()
            return

        nxt = self._cover_current + 1
        if nxt < len(self._cover_points):
            self.focus_cover_point(nxt)
        else:
            self._finish_cover_sequence()

    def _finish_cover_sequence(self):
        self._cover_current = -1
        self._redraw_cover_points()
        self.cover_focus_changed.emit(-1, len(self._cover_points))

    def set_cover_zoom_frac(self, frac: float):
        """Set how far the view zooms in on each point during classification."""
        self._cover_zoom_frac = max(0.01, frac)
        # Re-apply immediately if a point is currently focused
        if 0 <= self._cover_current < len(self._cover_points):
            self._zoom_to_cover_point(self._cover_current)

    def _zoom_to_cover_point(self, idx: int):
        p = self._cover_points[idx]
        half = max(30, int(min(self._img_w, self._img_h) * self._cover_zoom_frac))
        rect = QRectF(p["x"] - half, p["y"] - half, half * 2, half * 2)
        self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)
        self._emit_zoom()

    def set_cover_aoi(self, shape: dict | None):
        self._cover_aoi = dict(shape) if shape else None
        self._redraw_aoi()

    def begin_aoi_draw(self, shape: str):
        """Enter a one-shot mode where the next drag defines an AOI rect/circle."""
        self._aoi_draw_shape = shape if shape in ("rect", "circle") else None
        if self._aoi_draw_shape:
            self.setCursor(QCursor(Qt.CursorShape.CrossCursor))

    def _color_for_label(self, name: str | None) -> QColor:
        if name and name in self._cover_label_colors:
            return QColor(self._cover_label_colors[name])
        return QColor(210, 210, 210)   # unclassified

    def _redraw_cover_points(self):
        for item in self._cover_items:
            self._scene.removeItem(item)
        self._cover_items = []
        if self._bg_item is None:
            return
        R = 9
        for i, p in enumerate(self._cover_points):
            labeled = bool(p.get("label"))
            color = self._color_for_label(p.get("label")) if labeled else QColor(255, 255, 255)

            def _ring(radius, qcolor, width, z):
                item = QGraphicsEllipseItem(-radius, -radius, radius * 2, radius * 2)
                item.setPos(p["x"], p["y"])
                item.setZValue(z)
                item.setFlag(QGraphicsEllipseItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
                item.setBrush(QBrush(Qt.BrushStyle.NoBrush))   # transparent centre
                pen = QPen(qcolor, width)
                pen.setCosmetic(True)
                item.setPen(pen)
                self._scene.addItem(item)
                self._cover_items.append(item)

            # Black outline behind a coloured ring; centre stays see-through
            _ring(R, QColor(0, 0, 0), 4, 29)      # black outline
            _ring(R, color, 2, 30)                # coloured ring

            # Flag auto-classified points the model was unsure about
            conf = p.get("conf")
            if labeled and conf is not None and conf < LOW_CONF:
                _ring(R + 3, QColor(255, 140, 0), 2, 31)   # orange = review me

            # Highlight the point currently being classified
            if i == self._cover_current:
                _ring(R + 6, QColor(255, 230, 0), 2, 32)

    def _redraw_aoi(self):
        if self._aoi_item is not None:
            self._scene.removeItem(self._aoi_item)
            self._aoi_item = None
        if not self._cover_aoi or self._bg_item is None:
            return
        pen = QPen(QColor(0, 220, 255), 2)
        pen.setCosmetic(True)
        pen.setStyle(Qt.PenStyle.DashLine)
        s = self._cover_aoi
        if s.get("type") == "rect":
            x0, x1 = sorted((s["x0"], s["x1"]))
            y0, y1 = sorted((s["y0"], s["y1"]))
            item = QGraphicsRectItem(x0, y0, x1 - x0, y1 - y0)
        elif s.get("type") == "circle":
            item = QGraphicsEllipseItem(s["cx"] - s["r"], s["cy"] - s["r"],
                                        s["r"] * 2, s["r"] * 2)
        else:
            return
        item.setZValue(18)
        item.setPen(pen)
        item.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        self._scene.addItem(item)
        self._aoi_item = item

    def _nearest_cover_point(self, scene_pos: QPointF) -> int | None:
        if not self._cover_points:
            return None
        view_scale = self.transform().m11()
        thresh = 14 / view_scale if view_scale > 0 else 14
        best, best_d = None, thresh
        for i, p in enumerate(self._cover_points):
            d = math.hypot(scene_pos.x() - p["x"], scene_pos.y() - p["y"])
            if d <= best_d:
                best, best_d = i, d
        return best

    def _aoi_shape_from_drag(self, start: QPointF, end: QPointF) -> dict:
        """Build an AOI shape dict from a drag, clamped to the image bounds."""
        x0 = max(0.0, min(start.x(), self._img_w))
        y0 = max(0.0, min(start.y(), self._img_h))
        x1 = max(0.0, min(end.x(),   self._img_w))
        y1 = max(0.0, min(end.y(),   self._img_h))
        if self._aoi_draw_shape == "circle":
            cx, cy = x0, y0
            r = math.hypot(x1 - x0, y1 - y0)
            return {"type": "circle", "cx": cx, "cy": cy, "r": r}
        return {"type": "rect", "x0": x0, "y0": y0, "x1": x1, "y1": y1}

    # ── Brush painting ────────────────────────────────────────────────

    def _apply_brush(self, cx: int, cy: int):
        if self._image_bgr is None:
            return
        h, w = self._img_h, self._img_w
        r    = self._brush_size
        y0, y1 = max(0, cy - r), min(h, cy + r + 1)
        x0, x1 = max(0, cx - r), min(w, cx + r + 1)
        if y0 >= y1 or x0 >= x1:
            return
        yy, xx = np.ogrid[y0:y1, x0:x1]
        circle  = (xx - cx)**2 + (yy - cy)**2 <= r**2

        if self._tool == TOOL_BRUSH_ADD:
            if self._mask_footprint is None:
                self._mask_footprint = np.zeros((h, w), dtype=bool)
            if self._mask_dead is None:
                self._mask_dead = np.zeros((h, w), dtype=bool)
            self._mask_footprint[y0:y1, x0:x1][circle] = True

        elif self._tool == TOOL_BRUSH_ERASE:
            if self._mask_footprint is None:
                return
            self._mask_footprint[y0:y1, x0:x1][circle] = False
            if self._mask_dead is not None:
                self._mask_dead[y0:y1, x0:x1][circle] = False

        elif self._tool == TOOL_BRUSH_DEAD:
            if self._mask_footprint is None:
                return
            if self._mask_dead is None:
                self._mask_dead = np.zeros((h, w), dtype=bool)
            fp = self._mask_footprint[y0:y1, x0:x1]
            self._mask_dead[y0:y1, x0:x1][circle & fp] = True

        elif self._tool == TOOL_BRUSH_ALIVE:
            if self._mask_dead is None:
                return
            self._mask_dead[y0:y1, x0:x1][circle] = False

        self._redraw_mask_overlay()

    # ── Helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _bgr_to_pixmap(image_bgr: np.ndarray) -> QPixmap:
        rgb  = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, w * ch, QImage.Format.Format_RGB888)
        return QPixmap.fromImage(qimg)
