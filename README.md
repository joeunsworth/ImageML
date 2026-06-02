# ImageK — Coral Image Analyzer

A desktop tool for measuring coral colony footprint and mortality from research photos.

---

## What it does

1. **Scale ring detection** — automatically finds the scale ring in each photo (or inherits the previous image's ring). Drag the handles to adjust.
2. **Coral mask (SAM)** — click one or two points on the coral to generate a segmentation mask using Meta's Segment Anything Model. Refine with brush tools.
3. **Mortality classification** — auto-classifies white/bleached pixels within the mask using HSV thresholds. Paint corrections with the dead/alive brush tools.
4. **Batch review** — thumbnail strip at the bottom lets you navigate, review, and approve all images in a batch. Results are saved to a single CSV.

---

## Requirements

- Python 3.9+
- macOS (tested) / Linux / Windows

---

## Installation

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/ImageK.git
cd ImageK
```

### 2. Create a virtual environment (recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### 3. Install PyTorch (CPU build — smaller download)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### 4. Install remaining dependencies

```bash
pip install -r requirements.txt
```

### 5. Download the SAM model weights

The app will prompt you to download the weights automatically on first launch, or you can download them manually:

- [sam_vit_b_01ec64.pth](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth) (~375 MB)

Place the file in a `models/` folder inside the project directory.

---

## Running the app

```bash
python app.py
```

---

## Keyboard shortcuts

| Key | Action |
|-----|--------|
| `W` | SAM point — coral |
| `A` | SAM point — background |
| `S` | Brush — add to mask |
| `D` | Brush — erase from mask |
| `E` | Brush — paint dead |
| `R` | Brush — paint alive |
| `[` / `]` | Decrease / increase brush size |
| `F` | Fit image to window |
| `⌘ =` / `⌘ -` | Zoom in / out |
| `Space` (hold) | Hide overlay / pan |
| `⌘ Z` | Undo |
| `⌘ ←` / `⌘ →` | Previous / next image |
| `⌘ ↵` | Approve & advance |

---

## Output

Approving an image writes a row to `results.csv` in the chosen output folder:

| Column | Description |
|--------|-------------|
| `filename` | Source image filename |
| `scale_diameter_mm` | Entered scale ring diameter |
| `footprint_cm2` | Total colony footprint area |
| `dead_cm2` | Dead/bleached tissue area |
| `alive_cm2` | Live tissue area |
| `mortality_pct` | Dead ÷ footprint × 100 |
| `notes` | Free-text notes |

---

## Acknowledgements

- [Segment Anything Model (SAM)](https://github.com/facebookresearch/segment-anything) by Meta AI
- [OpenCV](https://opencv.org/) for scale ring detection
