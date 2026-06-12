import cv2
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


SCALE_RING = "ring"
SCALE_LINE = "line"


@dataclass
class ImageState:
    image_path: Path
    image_bgr: np.ndarray

    # Scale reference type: "ring" (circular) or "line" (straight ruler/bar)
    scale_type: str = SCALE_RING

    # Ring scale — circle in image pixel coordinates
    scale_cx: float = 0.0
    scale_cy: float = 0.0
    scale_radius: float = 0.0   # inner radius, pixels

    # Line scale — two endpoints in image pixel coordinates
    scale_x1: float = 0.0
    scale_y1: float = 0.0
    scale_x2: float = 0.0
    scale_y2: float = 0.0

    # Known real-world length of the scale reference, in mm.
    # For a ring this is its inner diameter; for a line it is the bar length.
    scale_diameter_mm: float = 0.0

    # Full-resolution boolean masks
    mask_footprint: Optional[np.ndarray] = None  # total coral colony footprint
    mask_dead: Optional[np.ndarray] = None        # dead tissue within footprint

    # SAM interaction points: list of (x, y, label)
    sam_points: list = field(default_factory=list)

    # Benthic cover point-count: list of {"x": int, "y": int, "label": str|None}
    cover_points: list = field(default_factory=list)
    # Drawn AOI shape: {"type":"rect","x0","y0","x1","y1"} or
    #                  {"type":"circle","cx","cy","r"} or None
    cover_aoi: Optional[dict] = None

    approved: bool = False
    notes: str = ""

    # ML workflow flags
    is_labeled: bool = False        # manually annotated; used as training data
    is_auto_processed: bool = False # mask was filled by the trained model


@dataclass
class Measurements:
    px_per_mm: float = 0.0
    coral_area_cm2: float = 0.0
    alive_area_cm2: float = 0.0
    dead_area_cm2: float = 0.0
    pct_mortality: float = 0.0
    feret_diameter_mm: float = 0.0   # maximum caliper diameter of the footprint
    perimeter_mm: float = 0.0        # outer contour length of the footprint


def scale_px_per_mm(state: ImageState) -> float:
    """
    Pixels-per-mm implied by the scale reference, or 0.0 if not set.

    Ring: pixels span the inner diameter (2 × radius).
    Line: pixels span the distance between the two endpoints.
    """
    if state.scale_diameter_mm <= 0:
        return 0.0
    if state.scale_type == SCALE_LINE:
        span_px = float(np.hypot(state.scale_x2 - state.scale_x1,
                                 state.scale_y2 - state.scale_y1))
    else:
        span_px = 2.0 * state.scale_radius
    if span_px <= 0:
        return 0.0
    return span_px / state.scale_diameter_mm


def _feret_and_perimeter_px(mask: np.ndarray) -> tuple[float, float]:
    """Return (max Feret diameter, outer perimeter) of a boolean mask, in pixels."""
    cnts, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not cnts:
        return 0.0, 0.0
    cnt = max(cnts, key=cv2.contourArea)

    perimeter = float(cv2.arcLength(cnt, True))

    # Max Feret diameter = largest distance between any two convex-hull vertices.
    hull = cv2.convexHull(cnt).reshape(-1, 2).astype(np.float64)
    if len(hull) < 2:
        return 0.0, perimeter
    diffs = hull[:, None, :] - hull[None, :, :]
    feret = float(np.sqrt((diffs ** 2).sum(axis=2)).max())
    return feret, perimeter


def compute_measurements(state: ImageState) -> Optional[Measurements]:
    px_per_mm = scale_px_per_mm(state)
    if px_per_mm <= 0:
        return None

    cm2_per_px2 = 1.0 / (px_per_mm ** 2) / 100.0

    m = Measurements(px_per_mm=round(px_per_mm, 4))

    if state.mask_footprint is not None and state.mask_footprint.any():
        footprint_px = int(state.mask_footprint.sum())
        dead_px = int(state.mask_dead.sum()) if state.mask_dead is not None else 0
        dead_px = min(dead_px, footprint_px)
        alive_px = footprint_px - dead_px

        m.coral_area_cm2 = round(footprint_px * cm2_per_px2, 4)
        m.alive_area_cm2 = round(alive_px * cm2_per_px2, 4)
        m.dead_area_cm2 = round(dead_px * cm2_per_px2, 4)
        m.pct_mortality = round(dead_px / footprint_px * 100, 2) if footprint_px > 0 else 0.0

        feret_px, perim_px = _feret_and_perimeter_px(state.mask_footprint)
        m.feret_diameter_mm = round(feret_px / px_per_mm, 3)
        m.perimeter_mm = round(perim_px / px_per_mm, 3)

    return m


def auto_classify_mortality(
    footprint: np.ndarray,
    image_bgr: np.ndarray,
    sat_threshold: int = 40,
    val_threshold: int = 180,
) -> np.ndarray:
    """
    Within the coral footprint, flag white/bleached pixels as dead.

    Criteria (all three must be true):
      1. Low saturation  — bleached skeleton has little colour
      2. High brightness — bleached skeleton reflects a lot of light
      3. Low local texture — bleached skeleton is smoothly uniform;
         shaded live coral retains visible polyp structure even when
         it looks desaturated, so texture discriminates the two cases.

    Returns a boolean dead mask.
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    white = (s < sat_threshold) & (v > val_threshold)

    # Local texture: standard deviation in a small neighbourhood.
    # Kernel size ~2.5 % of the shorter image dimension, always odd.
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    k = max(7, int(min(h, w) * 0.025) | 1)
    blur      = cv2.blur(gray,        (k, k))
    sq_blur   = cv2.blur(gray * gray, (k, k))
    local_std = np.sqrt(np.maximum(0.0, sq_blur - blur * blur))

    # Threshold at 6 % of the 8-bit range (≈ 15 pixel-value units).
    # Bleached coral is nearly uniform white → local_std well below this.
    # Shaded live coral has visible structure → local_std above this.
    low_texture = local_std < (0.06 * 255.0)

    return footprint & white & low_texture


def render_annotation(state: ImageState, overlay_alpha: float = 0.40) -> np.ndarray:
    """
    Produce an annotated copy of the image:
    - Green tint for alive coral tissue
    - Red tint for dead coral tissue
    - Cyan scale reference (ring or line)
    """
    img = state.image_bgr.copy().astype(np.float32)
    overlay = img.copy()

    if state.mask_footprint is not None:
        alive = state.mask_footprint.copy()
        if state.mask_dead is not None:
            dead = state.mask_footprint & state.mask_dead
            alive = state.mask_footprint & ~state.mask_dead
            overlay[dead] = [0, 0, 210]    # BGR red
        overlay[alive] = [0, 210, 0]       # BGR green

    blended = cv2.addWeighted(overlay, overlay_alpha, img, 1.0 - overlay_alpha, 0)
    result = np.clip(blended, 0, 255).astype(np.uint8)

    # Draw scale reference
    if state.scale_type == SCALE_LINE:
        span = np.hypot(state.scale_x2 - state.scale_x1, state.scale_y2 - state.scale_y1)
        if span > 0:
            thick = max(2, int(span * 0.01))
            p1 = (int(state.scale_x1), int(state.scale_y1))
            p2 = (int(state.scale_x2), int(state.scale_y2))
            cv2.line(result, p1, p2, (0, 220, 255), thickness=thick)
            # End caps perpendicular to the line for readability
            cv2.circle(result, p1, thick + 1, (0, 220, 255), -1)
            cv2.circle(result, p2, thick + 1, (0, 220, 255), -1)
    elif state.scale_radius > 0:
        cv2.circle(
            result,
            (int(state.scale_cx), int(state.scale_cy)),
            int(state.scale_radius),
            (0, 220, 255),  # BGR yellow-orange
            thickness=max(2, int(state.scale_radius * 0.01)),
        )

    return result
