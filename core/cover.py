"""
Benthic cover point-count engine.

Implements the CPCe / CoralNet point-count paradigm: scatter N points over an
area of interest, assign each a class label, and report percent cover per class.

This module is pure (numpy only) so it can be unit-tested without any GUI.
"""
import numpy as np

from core.measurements import SCALE_RING

# Point layouts
LAYOUT_RANDOM     = "random"
LAYOUT_STRATIFIED = "stratified"   # one random point per grid cell
LAYOUT_GRID       = "grid"         # regular grid

# Area-of-interest modes
AOI_WHOLE         = "whole"          # the entire image
AOI_RING_TO_CORAL = "ring_to_coral"  # inside the scale ring, outside the coral mask
AOI_RECT          = "rect"           # a user-drawn rectangle
AOI_CIRCLE        = "circle"         # a user-drawn circle

# Modes that require the user to draw a shape (stored in state.cover_aoi)
AOI_DRAWN = (AOI_RECT, AOI_CIRCLE)

# Default editable label set (name + display colour)
DEFAULT_LABELS = [
    {"name": "Hard coral",     "color": "#e06666"},
    {"name": "Soft coral",     "color": "#e69138"},
    {"name": "Macroalgae",     "color": "#6aa84f"},
    {"name": "Turf algae",     "color": "#93c47d"},
    {"name": "CCA",            "color": "#c27ba0"},   # crustose coralline algae
    {"name": "Sediment",       "color": "#d9c27e"},
    {"name": "Bare substrate", "color": "#b7b7b7"},
    {"name": "Other",          "color": "#6fa8dc"},
]

DEFAULT_COVER_CONFIG = {
    "enabled":    False,
    "n_points":   50,
    "layout":     LAYOUT_STRATIFIED,
    "aoi_mode":   AOI_WHOLE,
    "zoom_level": 4,          # 1 (wide) … 10 (very close); see ZOOM_LEVEL_TO_FRAC
    "labels":     DEFAULT_LABELS,
}


def zoom_level_to_frac(level: int) -> float:
    """Map a classify-zoom level (1..10) to a half-window fraction of the image.

    Higher level = more zoomed in. Level 4 → 0.06 (the original default).
    """
    level = max(1, min(10, int(level)))
    return 0.24 / level


def compute_aoi(state, mode: str) -> np.ndarray:
    """
    Boolean HxW mask of pixels eligible for point placement.

    AOI_WHOLE         → the whole image.
    AOI_RING_TO_CORAL → inside the scale-ring disk and outside the coral mask
                        (the substrate band between the ring and the colony).
                        Falls back to the whole image if there is no ring.
    """
    h, w = state.image_bgr.shape[:2]

    if (mode == AOI_RING_TO_CORAL
            and state.scale_type == SCALE_RING
            and state.scale_radius > 0):
        yy, xx = np.ogrid[:h, :w]
        disk = ((xx - state.scale_cx) ** 2 + (yy - state.scale_cy) ** 2
                <= state.scale_radius ** 2)
        aoi = disk
        if state.mask_footprint is not None:
            aoi = aoi & ~state.mask_footprint.astype(bool)
        return aoi

    shape = state.cover_aoi
    if mode == AOI_RECT and shape and shape.get("type") == "rect":
        x0 = int(max(0, min(shape["x0"], shape["x1"])))
        x1 = int(min(w, max(shape["x0"], shape["x1"])))
        y0 = int(max(0, min(shape["y0"], shape["y1"])))
        y1 = int(min(h, max(shape["y0"], shape["y1"])))
        aoi = np.zeros((h, w), dtype=bool)
        aoi[y0:y1, x0:x1] = True
        return aoi

    if mode == AOI_CIRCLE and shape and shape.get("type") == "circle":
        yy, xx = np.ogrid[:h, :w]
        aoi = ((xx - shape["cx"]) ** 2 + (yy - shape["cy"]) ** 2
               <= shape["r"] ** 2)
        return aoi

    # Drawn mode selected but no shape drawn yet → nothing eligible
    if mode in AOI_DRAWN:
        return np.zeros((h, w), dtype=bool)

    return np.ones((h, w), dtype=bool)


def generate_points(aoi: np.ndarray, n: int, layout: str,
                    rng: np.random.Generator | None = None) -> list[dict]:
    """
    Place up to *n* points within the AOI using the chosen layout.
    Returns a list of {"x": int, "y": int, "label": None} dicts.
    """
    if rng is None:
        rng = np.random.default_rng()

    ys, xs = np.where(aoi)
    if len(xs) == 0 or n <= 0:
        return []

    coords: list[tuple[int, int]] = []

    if layout == LAYOUT_RANDOM:
        idx = rng.choice(len(xs), size=min(n, len(xs)), replace=False)
        coords = [(int(xs[i]), int(ys[i])) for i in idx]
    else:
        # Grid geometry over the AOI's bounding box
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        cols = int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / cols))
        cw = (x1 - x0 + 1) / cols
        ch = (y1 - y0 + 1) / rows

        for r in range(rows):
            for c in range(cols):
                if len(coords) >= n:
                    break
                cx0, cx1 = int(x0 + c * cw), int(x0 + (c + 1) * cw)
                cy0, cy1 = int(y0 + r * ch), int(y0 + (r + 1) * ch)

                if layout == LAYOUT_GRID:
                    px = min(aoi.shape[1] - 1, (cx0 + cx1) // 2)
                    py = min(aoi.shape[0] - 1, (cy0 + cy1) // 2)
                    if aoi[py, px]:
                        coords.append((px, py))
                else:  # LAYOUT_STRATIFIED — one random AOI pixel per cell
                    sub = aoi[cy0:cy1, cx0:cx1]
                    sy, sx = np.where(sub)
                    if len(sx):
                        j = int(rng.integers(len(sx)))
                        coords.append((cx0 + int(sx[j]), cy0 + int(sy[j])))

    return [{"x": x, "y": y, "label": None} for x, y in coords]


def cover_stats(cover_points: list[dict], label_names: list[str]):
    """
    Return (counts, classified, total, percents).

    counts    — {label: count} for every configured label
    classified — number of points with a label assigned
    total      — total number of points
    percents   — {label: % of classified points}
    """
    counts = {name: 0 for name in label_names}
    classified = 0
    for p in cover_points:
        lab = p.get("label")
        if lab:
            counts[lab] = counts.get(lab, 0) + 1
            classified += 1
    total = len(cover_points)
    percents = {
        name: (counts[name] / classified * 100.0 if classified else 0.0)
        for name in counts
    }
    return counts, classified, total, percents
