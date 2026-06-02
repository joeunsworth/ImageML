import cv2
import numpy as np
from typing import Optional


def detect_scale_circle(
    image: np.ndarray,
    min_radius_frac: float = 0.08,
    max_radius_frac: float = 0.65,
) -> Optional[tuple[float, float, float]]:
    """
    Detect the scale ring using Hough circle transform.
    Uses HOUGH_GRADIENT_ALT which handles partially occluded circles
    (e.g. a hand blocking part of the ring) much better than the
    standard method.

    Returns (cx, cy, radius) in original image pixel coordinates, or None.
    """
    h, w = image.shape[:2]
    work_size = 1000
    scale = work_size / max(h, w)
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 2)

    sh, sw = small.shape[:2]
    min_r = int(min(sh, sw) * min_radius_frac)
    max_r = int(min(sh, sw) * max_radius_frac)
    min_dist = int(min(sh, sw) * 0.3)

    # HOUGH_GRADIENT_ALT: param2 is a completeness ratio (0–1).
    # 0.6 means the ring only needs ~60 % of its arc visible to be detected,
    # which handles hands/objects partially covering the ring.
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT_ALT,
        dp=1.5,
        minDist=min_dist,
        param1=300,
        param2=0.6,
        minRadius=min_r,
        maxRadius=max_r,
    )

    if circles is None:
        return None

    circles = np.round(circles[0]).astype(int)
    # Prefer the largest circle (scale ring is typically the most prominent)
    circles = sorted(circles, key=lambda c: c[2], reverse=True)
    best = circles[0]

    cx = best[0] / scale
    cy = best[1] / scale
    r  = best[2] / scale
    return (cx, cy, r)
