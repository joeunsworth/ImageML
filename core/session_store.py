"""
session_store — persists per-image annotation state between app sessions.

A single compressed numpy archive (imagek_session.npz) is written to the
output folder after every approval.  On batch re-open, if that file exists
alongside the output folder, previously approved images are restored with
their masks, scale circle, SAM points, notes, and ML flags intact.

File layout inside the .npz
----------------------------
  meta         — JSON string: list of per-image metadata dicts
  footprint_N  — uint8 mask array for image index N (omitted if None)
  dead_N       — uint8 dead-tissue mask for image index N (omitted if None)
"""
import json
import numpy as np
from pathlib import Path


SESSION_FILE        = "imagek_session.npz"
BATCH_SETTINGS_FILE = "imagek_batch.json"
COVER_CONFIG_FILE   = "imagek_cover.json"


def save_cover_config(output_dir: Path, config: dict):
    """Persist the benthic-cover configuration (labels, point count, layout, AOI)."""
    try:
        with open(output_dir / COVER_CONFIG_FILE, "w") as f:
            json.dump(config, f, indent=2)
    except OSError:
        pass


def load_cover_config(output_dir: Path) -> dict | None:
    """Return the saved cover configuration for *output_dir*, or None if absent."""
    path = output_dir / COVER_CONFIG_FILE
    if not path.exists():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def save_batch_settings(output_dir: Path, scale_type: str, scale_length_mm: float):
    """Persist batch-wide scale settings so a resumed batch can pre-fill them."""
    data = {"scale_type": scale_type, "scale_length_mm": scale_length_mm}
    try:
        with open(output_dir / BATCH_SETTINGS_FILE, "w") as f:
            json.dump(data, f, indent=2)
    except OSError:
        pass


def load_batch_settings(output_dir: Path) -> dict | None:
    """Return saved batch scale settings for *output_dir*, or None if absent."""
    path = output_dir / BATCH_SETTINGS_FILE
    if not path.exists():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def save_session(states, output_dir: Path):
    """Write all annotation state to {output_dir}/imagek_session.npz."""
    meta = []
    arrays = {}

    for i, s in enumerate(states):
        meta.append({
            "filename":        s.image_path.name,
            "scale_type":      s.scale_type,
            "scale_cx":        s.scale_cx,
            "scale_cy":        s.scale_cy,
            "scale_radius":    s.scale_radius,
            "scale_x1":        s.scale_x1,
            "scale_y1":        s.scale_y1,
            "scale_x2":        s.scale_x2,
            "scale_y2":        s.scale_y2,
            "scale_diameter_mm": s.scale_diameter_mm,
            "notes":           s.notes,
            "approved":        s.approved,
            "is_labeled":      s.is_labeled,
            "is_auto_processed": s.is_auto_processed,
            "sam_points":      s.sam_points,
            "cover_points":    s.cover_points,
            "cover_aoi":       s.cover_aoi,
        })
        if s.mask_footprint is not None:
            arrays[f"footprint_{i}"] = s.mask_footprint.astype(np.uint8)
        if s.mask_dead is not None:
            arrays[f"dead_{i}"] = s.mask_dead.astype(np.uint8)

    arrays["meta"] = np.array([json.dumps(meta)])
    np.savez_compressed(output_dir / SESSION_FILE, **arrays)


def load_session(states, output_dir: Path) -> int:
    """
    Restore annotation state from {output_dir}/imagek_session.npz into
    the ImageState objects in *states* (matched by filename).

    Returns the number of images restored.
    """
    path = output_dir / SESSION_FILE
    if not path.exists():
        return 0

    archive  = np.load(path, allow_pickle=False)
    meta     = json.loads(str(archive["meta"][0]))

    # Build a lookup from filename → (meta_entry, archive_index)
    lookup = {entry["filename"]: (entry, i) for i, entry in enumerate(meta)}

    restored = 0
    for state in states:
        if state.image_path.name not in lookup:
            continue

        entry, i = lookup[state.image_path.name]

        state.scale_type      = entry.get("scale_type", state.scale_type)
        state.scale_cx        = entry["scale_cx"]
        state.scale_cy        = entry["scale_cy"]
        state.scale_radius    = entry["scale_radius"]
        state.scale_x1        = entry.get("scale_x1", 0.0)
        state.scale_y1        = entry.get("scale_y1", 0.0)
        state.scale_x2        = entry.get("scale_x2", 0.0)
        state.scale_y2        = entry.get("scale_y2", 0.0)
        state.scale_diameter_mm = entry.get("scale_diameter_mm", state.scale_diameter_mm)
        state.notes           = entry["notes"]
        state.approved        = entry["approved"]
        state.is_labeled      = entry["is_labeled"]
        state.is_auto_processed = entry["is_auto_processed"]
        state.sam_points      = [tuple(p) for p in entry["sam_points"]]
        state.cover_points    = [dict(p) for p in entry.get("cover_points", [])]
        state.cover_aoi       = entry.get("cover_aoi")

        fp_key   = f"footprint_{i}"
        dead_key = f"dead_{i}"
        state.mask_footprint = archive[fp_key].astype(bool)   if fp_key   in archive else None
        state.mask_dead      = archive[dead_key].astype(bool) if dead_key in archive else None

        restored += 1

    return restored
