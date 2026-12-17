# ImageML — Coral Image Analyzer

A desktop tool for measuring coral colony **footprint**, **tissue mortality**, and
**benthic cover** from research photographs — with per-experiment machine
learning that you train on your own corals so the app can do most of the work,
leaving you to review and correct.

It builds on a manual, scale-referenced measurement workflow and adds three
ML-assisted layers: coral segmentation, mortality classification, and a
CPCe/CoralNet-style benthic-cover point classifier.

---

## What it does

**Per-image measurement**
1. **Scale reference** — auto-detects a circular scale ring (or use a straight
   ruler/bar). The scale is inherited from the previous image and remembered per
   batch. An optional auto-zoom frames the scale for precise placement, with a
   magnifier loupe while dragging handles.
2. **Coral footprint** — click a point or two and SAM (Segment Anything) outlines
   the colony; refine with brush tools. Reports area, **Feret diameter**, and
   **perimeter**.
3. **Mortality** — auto-classifies bleached (white, low-texture) tissue within the
   footprint; paint dead/alive corrections by hand.
4. **Benthic cover** *(optional)* — scatter point-count points over an area of
   interest (whole image, a drawn rectangle/circle, or the band inside the scale
   ring and outside the coral) and classify each into your own editable class set.

**Train-once, then auto-process**
- **Coral segmentation model**: label a handful of images, then train a
  lightweight U-Net (frozen MobileNetV2 encoder) to auto-fill masks for the rest
  of the batch.
- **Benthic-cover classifier**: confirm some points, then a logistic-regression
  head on MobileNetV2 patch features auto-labels the rest; low-confidence points
  are flagged and queued for review.
- Both models **retrain automatically on your corrections** and are saved per
  batch.

**Batch review** — a thumbnail film strip tracks progress (manual / auto /
approved). Every image is reviewed; results are written to CSV.

---

## Requirements

- Python 3.9+
- macOS (tested, incl. Apple-Silicon MPS), Linux, or Windows

---

## Installation

```bash
git clone https://github.com/joeunsworth/ImageML.git
cd ImageML

python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# PyTorch (CPU build shown; see pytorch.org for CUDA/MPS wheels)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

**SAM weights** (for coral segmentation) are downloaded on first launch when
prompted, or manually:
[sam_vit_b_01ec64.pth](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth)
(~375 MB) → place in a `models/` folder. The brush tools work without SAM.

---

## Running

```bash
python app.py
```

Open a batch (folder of images), set the scale type/length, optionally enable
benthic cover, choose an output folder, and start reviewing.

---

## Keyboard shortcuts

| Key | Action |
|-----|--------|
| `W` / `A` | SAM point — coral / background |
| `S` / `D` | Brush — add / erase mask |
| `E` / `R` | Brush — paint dead / alive |
| `M` | Measure distance (ruler) |
| `1`–`9` | Label highlighted cover point as the Nth class |
| `[` / `]` | Brush size − / + |
| `⌘`+scroll | Brush size |
| `F` | Fit image to window |
| `⌘ =` / `⌘ -` | Zoom in / out |
| `Space` (hold) | Hide overlay / pan |
| `⌘ Z` / `⌘ ⇧ Z` | Undo / redo |
| `⌘ ←` / `⌘ →` | Previous / next image |
| `⌘ ↵` | Approve & advance |

---

## Output

Per batch, in the chosen output folder:

- **`measurements.csv`** — one row per image: scale type & length, px/mm, coral
  area, alive/dead area, % mortality, Feret diameter, perimeter, notes.
- **`cover.csv`** *(if cover enabled)* — per-image point counts and percent cover
  for each class.
- **`*_annotated.jpg`** — annotated overlays.
- **`imagek_*.{json,npz,pth}`** — saved settings, session state, and trained
  models so a batch resumes exactly where you left off. (Git-ignored.)

---

## Validation against ImageJ

We measured 30 coral photographs from a nursery study (*Montastraea cavernosa*,
*Pseudodiploria clivosa* and *Acropora palmata*, 0.7 to 21.6 cm²) in ImageML,
then traced them again by hand in ImageJ without seeing the ImageML values.

| | Result |
|---|---|
| Mean difference | ImageJ 2.5% larger (95% CI 1.9 to 3.0%) |
| 95% limits of agreement | −0.5% to +5.5% |
| Largest single difference | 6.2% |
| Photos where ImageJ read larger | 29 of 30 |

ImageML reads slightly and consistently smaller than a hand trace, so the offset
largely cancels out of growth measured as change in the same colony over time.
The same person traced both sets, so this tests the software, not the observer.

---

## Acknowledgements

- [Segment Anything Model (SAM)](https://github.com/facebookresearch/segment-anything) — Meta AI
- [MobileNetV2](https://pytorch.org/vision/stable/models.html) feature encoder — torchvision
- Benthic point-count approach follows [CPCe](https://hcas.nova.edu/tools-resources/cpce.html)
  and [CoralNet](https://github.com/coralnet/coralnet)
- [OpenCV](https://opencv.org/), [PyQt6](https://www.riverbankcomputing.com/software/pyqt/)

---

## License

[MIT](LICENSE)
