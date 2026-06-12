import csv
from pathlib import Path
from core.measurements import ImageState, Measurements


FIELDNAMES = [
    "filename",
    "scale_type",
    "scale_length_mm",
    "px_per_mm",
    "coral_area_cm2",
    "alive_area_cm2",
    "dead_area_cm2",
    "pct_mortality",
    "feret_diameter_mm",
    "perimeter_mm",
    "notes",
]


class CSVWriter:
    def __init__(self, path: Path):
        self.path = path
        self._written = set()
        # Write header if file is new
        if not path.exists():
            with open(path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
                writer.writeheader()

    def write_row(self, state: ImageState, measurements: Measurements):
        filename = state.image_path.name
        row = {
            "filename": filename,
            "scale_type": state.scale_type,
            "scale_length_mm": state.scale_diameter_mm,
            "px_per_mm": measurements.px_per_mm,
            "coral_area_cm2": measurements.coral_area_cm2,
            "alive_area_cm2": measurements.alive_area_cm2,
            "dead_area_cm2": measurements.dead_area_cm2,
            "pct_mortality": measurements.pct_mortality,
            "feret_diameter_mm": measurements.feret_diameter_mm,
            "perimeter_mm": measurements.perimeter_mm,
            "notes": state.notes,
        }
        mode = "a"
        with open(self.path, mode, newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writerow(row)
        self._written.add(filename)


class CoverCSVWriter:
    """
    Writes benthic-cover point-count results in wide format: one row per image
    with per-label point counts and percent cover. The label columns are fixed
    at construction time from the project's configured label set.
    """

    def __init__(self, path: Path, label_names: list[str]):
        self.path = path
        self._labels = list(label_names)
        self._fieldnames = (
            ["filename", "aoi_mode", "total_points", "classified_points"]
            + [f"{name}_n"   for name in self._labels]
            + [f"{name}_pct" for name in self._labels]
        )
        if not path.exists():
            with open(path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=self._fieldnames).writeheader()

    def write_row(self, filename: str, aoi_mode: str,
                  counts: dict, classified: int, total: int, percents: dict):
        row = {
            "filename": filename,
            "aoi_mode": aoi_mode,
            "total_points": total,
            "classified_points": classified,
        }
        for name in self._labels:
            row[f"{name}_n"]   = counts.get(name, 0)
            row[f"{name}_pct"] = round(percents.get(name, 0.0), 2)
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self._fieldnames).writerow(row)
