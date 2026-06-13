"""
PointClassifier — CoralNet-style local classifier for benthic-cover points.

For each point we crop a patch, run it through the (frozen) MobileNetV2 encoder
to get a 1280-d feature vector, and train a lightweight multinomial
logistic-regression head on the user's confirmed points. Prediction returns a
label and a confidence (max soft-max probability) so low-confidence points can
be flagged for review.

This reuses the same ImageNet backbone as the segmentation model, so it is very
data-efficient — a handful of confirmed points per class is enough to start.
"""
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image as PILImage

from core.segmentation_model import _load_mobilenetv2_features, get_device

PATCH       = 96          # patch size (px) cropped around each point
BATCH       = 64          # patches per forward pass
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]
LOW_CONFIDENCE = 0.70     # predictions below this are flagged for review


class _Featurizer(nn.Module):
    """Frozen MobileNetV2 features → global average pool → 1280-d vector."""

    def __init__(self):
        super().__init__()
        self.features = _load_mobilenetv2_features()
        for p in self.features.parameters():
            p.requires_grad = False
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.pool(x).flatten(1)


def _patch_tensor(image_bgr: np.ndarray, x: int, y: int) -> torch.Tensor:
    h, w = image_bgr.shape[:2]
    half = PATCH // 2
    patch = np.zeros((PATCH, PATCH, 3), dtype=np.uint8)
    x0, y0 = int(x) - half, int(y) - half
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x0 + PATCH), min(h, y0 + PATCH)
    if sx1 > sx0 and sy1 > sy0:
        patch[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = image_bgr[sy0:sy1, sx0:sx1]
    rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
    t = TF.to_tensor(PILImage.fromarray(rgb))
    return TF.normalize(t, _IMAGENET_MEAN, _IMAGENET_STD)


class PointClassifier:
    def __init__(self):
        self._device = get_device()
        self._feat: _Featurizer | None = None
        self._linear: nn.Linear | None = None
        self._labels: list[str] = []
        self._mean: torch.Tensor | None = None
        self._std: torch.Tensor | None = None
        self._trained = False

    @property
    def is_trained(self) -> bool:
        return self._trained

    def _ensure_feat(self):
        if self._feat is None:
            self._feat = _Featurizer().to(self._device).eval()

    def _extract(self, image_bgr: np.ndarray, points: list[dict]) -> torch.Tensor:
        """Return [N, 1280] features for the given points (on CPU)."""
        self._ensure_feat()
        out = []
        for i in range(0, len(points), BATCH):
            chunk = points[i:i + BATCH]
            ts = torch.stack([_patch_tensor(image_bgr, p["x"], p["y"]) for p in chunk])
            with torch.no_grad():
                f = self._feat(ts.to(self._device))
            out.append(f.cpu())
        return torch.cat(out) if out else torch.empty(0, 1280)

    # ── Training ──────────────────────────────────────────────────────

    def train(self, samples, labels, progress_cb=None):
        """
        samples: iterable of (image_bgr, points) where points have "label".
        labels:  ordered list of class names (defines output indices).
        progress_cb(done, total): optional, called as images are featurised.
        """
        self._labels = list(labels)
        idx = {name: i for i, name in enumerate(self._labels)}

        feats, ys = [], []
        total = len(samples)
        for k, (image_bgr, points) in enumerate(samples):
            confirmed = [p for p in points if p.get("label") in idx]
            if confirmed:
                feats.append(self._extract(image_bgr, confirmed))
                ys.extend(idx[p["label"]] for p in confirmed)
            if progress_cb:
                progress_cb(k + 1, total)

        if not feats:
            return False
        X = torch.cat(feats).float()
        y = torch.tensor(ys, dtype=torch.long)
        if len(torch.unique(y)) < 2:
            # Only one class present — nothing to discriminate yet
            return False

        # Standardise features
        self._mean = X.mean(0, keepdim=True)
        self._std = X.std(0, keepdim=True) + 1e-6
        Xn = ((X - self._mean) / self._std).to(self._device)
        y = y.to(self._device)

        self._linear = nn.Linear(X.shape[1], len(self._labels)).to(self._device)
        opt = torch.optim.Adam(self._linear.parameters(), lr=0.01,
                               weight_decay=1e-4, foreach=False)
        on_mps = str(self._device) == "mps"
        for _ in range(300):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(self._linear(Xn), y)
            loss.backward()
            opt.step()
            if on_mps:
                torch.mps.synchronize()

        self._trained = True
        return True

    # ── Inference ─────────────────────────────────────────────────────

    def predict(self, image_bgr: np.ndarray, points: list[dict]) -> list[tuple[str, float]]:
        """Return [(label, confidence), ...] for each point."""
        if not self._trained or self._linear is None or not points:
            return []
        f = self._extract(image_bgr, points).float()
        Xn = ((f - self._mean) / self._std).to(self._device)
        with torch.no_grad():
            probs = F.softmax(self._linear(Xn), dim=1)
            conf, idx = probs.max(1)
        return [(self._labels[i], float(c)) for i, c in zip(idx.tolist(), conf.tolist())]

    # ── Persistence ───────────────────────────────────────────────────

    def save(self, path):
        if not self._trained or self._linear is None:
            return
        torch.save({
            "linear": self._linear.state_dict(),
            "labels": self._labels,
            "mean": self._mean,
            "std": self._std,
        }, path)

    def load(self, path) -> bool:
        try:
            data = torch.load(path, map_location=self._device, weights_only=False)
        except Exception:
            return False
        self._labels = data["labels"]
        self._mean = data["mean"]
        self._std = data["std"]
        self._linear = nn.Linear(self._mean.shape[1], len(self._labels)).to(self._device)
        self._linear.load_state_dict(data["linear"])
        self._trained = True
        return True

    def reset(self):
        self._linear = None
        self._labels = []
        self._trained = False
