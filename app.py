#!/usr/bin/env python3
"""
Coral Image Analyzer
Entry point — checks critical dependencies then launches the GUI.
"""
import sys


def _check_deps():
    missing = []
    for mod, pkg in [
        ("PyQt6", "PyQt6"),
        ("cv2", "opencv-python"),
        ("numpy", "numpy"),
        ("pandas", "pandas"),
    ]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)

    if missing:
        print("=" * 60)
        print("Missing required packages:")
        for m in missing:
            print(f"  pip install {m}")
        print("\nFor full install instructions see requirements.txt")
        print("=" * 60)
        sys.exit(1)


_check_deps()

from PyQt6.QtWidgets import QApplication
from ui.main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Coral Image Analyzer")
    app.setOrganizationName("CoralLab")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
