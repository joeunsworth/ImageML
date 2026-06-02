import csv
from pathlib import Path
from core.measurements import ImageState, Measurements


FIELDNAMES = [
    "filename",
    "scale_diameter_mm",
    "px_per_mm",
    "coral_area_cm2",
    "alive_area_cm2",
    "dead_area_cm2",
    "pct_mortality",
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
            "scale_diameter_mm": state.scale_diameter_mm,
            "px_per_mm": measurements.px_per_mm,
            "coral_area_cm2": measurements.coral_area_cm2,
            "alive_area_cm2": measurements.alive_area_cm2,
            "dead_area_cm2": measurements.dead_area_cm2,
            "pct_mortality": measurements.pct_mortality,
            "notes": state.notes,
        }
        mode = "a"
        with open(self.path, mode, newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writerow(row)
        self._written.add(filename)
