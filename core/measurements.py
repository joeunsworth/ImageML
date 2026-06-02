import cv2
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class ImageState:
    image_path: Path
    image_bgr: np.ndarray

    # Scale circle in image pixel coordinates
    scale_cx: float = 0.0
    scale_cy: float = 0.0
    scale_radius: float = 0.0   # inner radius, pixels
    scale_diameter_mm: float = 0.0

    # Full-resolution boolean masks
    mask_footprint: Optional[np.ndarray] = None  # total coral colony footprint
    mask_dead: Optional[np.ndarray] = None        # dead tissue within footprint

    # SAM interaction points: list of (x, y, label)
    sam_points: list = field(default_factory=list)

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


def compute_measurements(state: ImageState) -> Optional[Measurements]:
    if state.scale_radius <= 0 or state.scale_diameter_mm <= 0:
        return None

    px_per_mm = (2.0 * state.scale_radius) / state.scale_diameter_mm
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
    - Cyan circle for the scale ring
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

    # Draw scale ring
    if state.scale_radius > 0:
        cv2.circle(
            result,
            (int(state.scale_cx), int(state.scale_cy)),
            int(state.scale_radius),
            (0, 220, 255),  # BGR yellow-orange
            thickness=max(2, int(state.scale_radius * 0.01)),
        )

    return result
