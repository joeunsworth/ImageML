"""
ExperimentTrainer — per-experiment ML model management.

Responsibilities:
  1. Train a CoralSegNet on a set of labeled ImageState objects.
  2. Run inference on new images to auto-fill the coral mask.
  3. Calibrate HSV mortality thresholds from labeled dead/alive masks.
  4. Save / load the trained decoder weights alongside the batch.

Training runs in a background QThread (see ui/training_dialog.py).
All public methods that do heavy work accept an optional `progress_cb`
and `cancel_check` so they integrate cleanly with Qt dialogs.
"""
import random
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from core.segmentation_model import CoralSegNet, get_device, _to_tensor, mask_to_tensor, INPUT_SIZE


# ── Constants ─────────────────────────────────────────────────────────────

INITIAL_EPOCHS = 80
UPDATE_EPOCHS  = 40
BATCH_SIZE     = 4
LR             = 1e-3
OVERSAMPLE     = 20   # augmented copies generated per labeled image per epoch cycle

_SAT_DEFAULT = 40
_VAL_DEFAULT = 180


# ── Augmentation ──────────────────────────────────────────────────────────

def _augment_pair(img_bgr: np.ndarray, mask: np.ndarray):
    h, w = img_bgr.shape[:2]

    # Horizontal / vertical flip
    if random.random() > 0.5:
        img_bgr = cv2.flip(img_bgr, 1)
        mask    = cv2.flip(mask,    1)
    if random.random() > 0.5:
        img_bgr = cv2.flip(img_bgr, 0)
        mask    = cv2.flip(mask,    0)

    # Random rotation (full 360°)
    angle = random.uniform(0, 360)
    M     = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    img_bgr = cv2.warpAffine(img_bgr, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    mask    = cv2.warpAffine(mask,    M, (w, h),
                             flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)

    # Random crop (75 – 100 % of original size) then resize back
    frac = random.uniform(0.75, 1.0)
    ch, cw = max(1, int(h * frac)), max(1, int(w * frac))
    y0 = random.randint(0, h - ch)
    x0 = random.randint(0, w - cw)
    img_bgr = cv2.resize(img_bgr[y0:y0+ch, x0:x0+cw], (w, h), interpolation=cv2.INTER_AREA)
    mask    = cv2.resize(mask[y0:y0+ch, x0:x0+cw],    (w, h), interpolation=cv2.INTER_NEAREST)

    # Brightness jitter (image only)
    if random.random() > 0.4:
        factor  = random.uniform(0.75, 1.25)
        img_bgr = np.clip(img_bgr.astype(np.float32) * factor, 0, 255).astype(np.uint8)

    # Saturation jitter (image only)
    if random.random() > 0.6:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * random.uniform(0.8, 1.2), 0, 255)
        img_bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    return img_bgr, mask


# ── Dataset ───────────────────────────────────────────────────────────────

class _CoralDataset(Dataset):
    def __init__(self, states, augment: bool = True):
        self._samples = [
            (s.image_bgr.copy(), s.mask_footprint.astype(np.uint8) * 255)
            for s in states
            if s.mask_footprint is not None and s.mask_footprint.max() > 0
        ]
        self._augment = augment
        self._n = len(self._samples)

    def __len__(self) -> int:
        return self._n * (OVERSAMPLE if self._augment else 1)

    def __getitem__(self, idx):
        img, mask = self._samples[idx % self._n]
        if self._augment:
            img, mask = _augment_pair(img.copy(), mask.copy())
        return _to_tensor(img), mask_to_tensor(mask)


# ── Loss ──────────────────────────────────────────────────────────────────

def _dice_bce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    bce  = F.binary_cross_entropy_with_logits(logits, targets)
    pred = torch.sigmoid(logits)
    inter = (pred * targets).sum(dim=[1, 2, 3])
    dice  = 1 - (2 * inter + 1) / (pred.sum(dim=[1, 2, 3]) + targets.sum(dim=[1, 2, 3]) + 1)
    return bce + dice.mean()


# ── Mortality calibration ─────────────────────────────────────────────────

def _calibrate_thresholds(states) -> tuple[int, int]:
    """
    Fit optimal HSV sat / val thresholds to labeled dead / alive masks.
    Maximises F1 score over a coarse grid search.
    Returns (sat_threshold, val_threshold).
    """
    dead_px_list, alive_px_list = [], []
    MAX_PX = 20_000   # sample cap per image to keep the search fast

    for s in states:
        if s.mask_dead is None or s.mask_footprint is None:
            continue
        footprint = s.mask_footprint > 0
        dead_mask = s.mask_dead > 0
        alive_mask = footprint & ~dead_mask

        hsv = cv2.cvtColor(s.image_bgr, cv2.COLOR_BGR2HSV)
        d = hsv[dead_mask]
        a = hsv[alive_mask]

        if len(d) > MAX_PX:
            d = d[np.random.choice(len(d), MAX_PX, replace=False)]
        if len(a) > MAX_PX:
            a = a[np.random.choice(len(a), MAX_PX, replace=False)]

        if len(d): dead_px_list.append(d)
        if len(a): alive_px_list.append(a)

    if not dead_px_list or not alive_px_list:
        return _SAT_DEFAULT, _VAL_DEFAULT

    dead_all  = np.vstack(dead_px_list)
    alive_all = np.vstack(alive_px_list)

    best_sat, best_val, best_f1 = _SAT_DEFAULT, _VAL_DEFAULT, -1.0

    for sat in range(10, 151, 10):
        for val in range(100, 241, 15):
            tp = int(np.sum((dead_all[:, 1] <= sat)  & (dead_all[:, 2] >= val)))
            fp = int(np.sum((alive_all[:, 1] <= sat) & (alive_all[:, 2] >= val)))
            fn = len(dead_all) - tp
            if tp == 0:
                continue
            prec = tp / (tp + fp + 1e-9)
            rec  = tp / (tp + fn + 1e-9)
            f1   = 2 * prec * rec / (prec + rec + 1e-9)
            if f1 > best_f1:
                best_f1, best_sat, best_val = f1, sat, val

    return best_sat, best_val


# ── Trainer ───────────────────────────────────────────────────────────────

class ExperimentTrainer:
    """
    Owns one CoralSegNet and the associated mortality thresholds for
    a single batch / experiment.

    Thread safety: `train()` is designed to run in a QThread.
    All other methods are called from the main thread.
    """

    def __init__(self):
        self._model: CoralSegNet | None = None
        self._device = get_device()
        self._sat_threshold = _SAT_DEFAULT
        self._val_threshold = _VAL_DEFAULT
        self._trained = False

    # ── Properties ────────────────────────────────────────────────────

    @property
    def is_trained(self) -> bool:
        return self._trained

    @property
    def sat_threshold(self) -> int:
        return self._sat_threshold

    @property
    def val_threshold(self) -> int:
        return self._val_threshold

    # ── Training ──────────────────────────────────────────────────────

    def train(
        self,
        labeled_states,
        epochs: int | None = None,
        progress_cb: Callable[[int, int, float], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ):
        """
        (Re)train on labeled_states.  Blocks the calling thread.

        Args:
            labeled_states: iterable of ImageState with mask_footprint set.
            epochs: override epoch count (defaults to INITIAL or UPDATE).
            progress_cb: called each epoch with (epoch, total, avg_loss).
            cancel_check: called each epoch; return True to abort.
        """
        valid = [s for s in labeled_states
                 if s.mask_footprint is not None and s.mask_footprint.max() > 0]
        if not valid:
            return

        n_epochs = epochs if epochs is not None else (
            INITIAL_EPOCHS if not self._trained else UPDATE_EPOCHS
        )

        if self._model is None:
            self._model = CoralSegNet().to(self._device)

        dataset    = _CoralDataset(valid, augment=True)
        loader     = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
        trainable  = [p for p in self._model.parameters() if p.requires_grad]
        # foreach=False: use scalar (non-grouped) inplace updates.
        # Grouped updates on MPS dispatch asynchronously and can modify a weight
        # between a forward pass recording its version and the backward pass
        # checking it, causing a version-counter mismatch crash.
        optimizer  = torch.optim.Adam(trainable, lr=LR, foreach=False)
        scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
        on_mps     = str(self._device) == "mps"

        self._model.train()
        # Keep frozen encoder blocks in eval mode so their BatchNorm layers
        # don't update running_mean/running_var inplace — those inplace updates
        # conflict with MPS autograd and crash loss.backward().
        for enc in (self._model._enc0, self._model._enc1, self._model._enc2,
                    self._model._enc3, self._model._enc4):
            enc.eval()

        for epoch in range(n_epochs):
            if cancel_check and cancel_check():
                return

            total = 0.0
            for imgs, masks in loader:
                imgs, masks = imgs.to(self._device), masks.to(self._device)
                optimizer.zero_grad(set_to_none=True)
                loss = _dice_bce(self._model(imgs), masks)
                loss.backward()
                optimizer.step()
                # Flush all pending MPS kernels so the next forward pass sees
                # the fully-updated weights before recording their version.
                if on_mps:
                    torch.mps.synchronize()
                total += loss.item()

            scheduler.step()
            if progress_cb:
                progress_cb(epoch + 1, n_epochs, total / max(len(loader), 1))

        self._sat_threshold, self._val_threshold = _calibrate_thresholds(valid)
        self._trained = True

    # ── Inference ─────────────────────────────────────────────────────

    def predict_mask(self, image_bgr: np.ndarray) -> np.ndarray | None:
        """Returns a binary uint8 mask (0 / 255), or None if not trained."""
        if not self._trained or self._model is None:
            return None
        return self._model.predict_mask(image_bgr)

    # ── Persistence ───────────────────────────────────────────────────

    def save(self, path: Path):
        """Save only the decoder + head weights and calibrated thresholds."""
        if self._model is None:
            return
        decoder_state = {
            k: v for k, v in self._model.state_dict().items()
            if k.startswith(("dec", "head"))
        }
        torch.save(
            {
                "decoder": decoder_state,
                "sat_threshold": self._sat_threshold,
                "val_threshold": self._val_threshold,
            },
            path,
        )

    def load(self, path: Path) -> bool:
        """
        Load previously saved decoder weights.
        Returns True on success, False if the file is missing or incompatible.
        Keys that don't exist in the current architecture (e.g. after a
        BatchNorm→GroupNorm change) are silently skipped so old saves don't
        crash the app — the affected layers simply keep their random init.
        """
        if not path.exists():
            return False
        try:
            data = torch.load(path, map_location=self._device, weights_only=True)
        except Exception:
            return False

        if self._model is None:
            self._model = CoralSegNet().to(self._device)

        current = self._model.state_dict()
        # Only apply saved keys that exist in the current model with matching shape
        compatible = {
            k: v for k, v in data.get("decoder", {}).items()
            if k in current and current[k].shape == v.shape
        }
        current.update(compatible)
        self._model.load_state_dict(current)
        self._sat_threshold = data.get("sat_threshold", _SAT_DEFAULT)
        self._val_threshold = data.get("val_threshold", _VAL_DEFAULT)
        self._trained = True
        return True

    def reset(self):
        """Discard the trained model (e.g. when loading a new batch)."""
        self._model = None
        self._trained = False
        self._sat_threshold = _SAT_DEFAULT
        self._val_threshold = _VAL_DEFAULT
