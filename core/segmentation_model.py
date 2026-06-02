"""
Lightweight U-Net for coral segmentation.

Encoder: MobileNetV2 pretrained on ImageNet — frozen during training.
Decoder: 4-level U-Net decoder trained from scratch on labeled images.

Training on 5-20 images with heavy augmentation typically converges in
under 5 minutes on Apple Silicon MPS.
"""
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms.functional as TF
from PIL import Image as PILImage

INPUT_SIZE = 256   # images are resized to this before passing through the model


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _load_mobilenetv2_features():
    """Load MobileNetV2 pretrained features, working around macOS SSL cert issues."""
    try:
        return models.mobilenet_v2(
            weights=models.MobileNet_V2_Weights.IMAGENET1K_V1
        ).features
    except Exception:
        import ssl
        import urllib.request
        import torch.hub as _hub

        ctx    = ssl._create_unverified_context()
        opener = urllib.request.build_opener(
            urllib.request.HTTPSHandler(context=ctx)
        )
        # torch.hub imports urlopen at module load time, so patch it there
        old_hub_urlopen = _hub.urlopen
        _hub.urlopen = opener.open
        try:
            return models.mobilenet_v2(
                weights=models.MobileNet_V2_Weights.IMAGENET1K_V1
            ).features
        finally:
            _hub.urlopen = old_hub_urlopen
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ── Building blocks ────────────────────────────────────────────────────────

class _DecoderBlock(nn.Module):
    """Upsample → concat skip → double conv."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        # GroupNorm instead of BatchNorm2d: no running-stat inplace updates,
        # which avoids a PyTorch MPS autograd bug that crashes backward().
        # Also works better than BatchNorm with the small batch sizes used here.
        num_groups = max(1, out_ch // 8)
        self.up   = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups, out_ch),
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups, out_ch),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        x = self.up(x)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ── Model ─────────────────────────────────────────────────────────────────

class CoralSegNet(nn.Module):
    """
    MobileNetV2 encoder (frozen) with a 4-level U-Net decoder.

    Skip-connection channels from MobileNetV2.features:
      enc0 → feats[0:1]   → 32 ch, H/2
      enc1 → feats[1:4]   → 24 ch, H/4
      enc2 → feats[4:7]   → 32 ch, H/8
      enc3 → feats[7:14]  → 96 ch, H/16
      enc4 → feats[14:19] → 1280 ch, H/32  (bottleneck)
    """

    def __init__(self):
        super().__init__()
        feats = _load_mobilenetv2_features()

        self._enc0 = feats[0:1]    # → 32 ch, H/2
        self._enc1 = feats[1:4]    # → 24 ch, H/4
        self._enc2 = feats[4:7]    # → 32 ch, H/8
        self._enc3 = feats[7:14]   # → 96 ch, H/16
        self._enc4 = feats[14:19]  # → 1280 ch, H/32

        # Freeze entire encoder
        for enc in (self._enc0, self._enc1, self._enc2, self._enc3, self._enc4):
            for p in enc.parameters():
                p.requires_grad = False

        # Trainable decoder
        self.dec4 = _DecoderBlock(1280, 96,  256)  # H/32 → H/16
        self.dec3 = _DecoderBlock(256,  32,  128)  # H/16 → H/8
        self.dec2 = _DecoderBlock(128,  24,   64)  # H/8  → H/4
        self.dec1 = _DecoderBlock(64,   32,   32)  # H/4  → H/2
        self.dec0 = _DecoderBlock(32,    0,   16)  # H/2  → H  (no skip)
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0  = self._enc0(x)          # 32 ch, H/2
        s1  = self._enc1(s0)         # 24 ch, H/4
        s2  = self._enc2(s1)         # 32 ch, H/8
        s3  = self._enc3(s2)         # 96 ch, H/16
        bot = self._enc4(s3)         # 1280 ch, H/32

        x = self.dec4(bot, s3)       # 256 ch, H/16
        x = self.dec3(x,   s2)       # 128 ch, H/8
        x = self.dec2(x,   s1)       #  64 ch, H/4
        x = self.dec1(x,   s0)       #  32 ch, H/2
        x = self.dec0(x)             #  16 ch, H
        return self.head(x)          #   1 ch, H  (logits)

    # ── Inference ─────────────────────────────────────────────────────

    def predict_mask(self, image_bgr: np.ndarray, threshold: float = 0.60) -> np.ndarray:
        """
        Return a binary uint8 mask (0 / 255) the same size as image_bgr.

        Post-processing applied after thresholding:
          1. Morphological opening  — removes thin false-positive protrusions
             at shadow boundaries adjacent to the coral colony.
          2. Largest connected component — discards isolated blobs that are
             clearly not the main coral colony.
          3. Morphological closing  — fills small holes inside the mask.
        """
        device = next(self.head.parameters()).device
        h, w   = image_bgr.shape[:2]

        tensor = _to_tensor(image_bgr).unsqueeze(0).to(device)
        self.eval()
        with torch.no_grad():
            logits = self(tensor)

        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
        prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = (prob > threshold).astype(np.uint8)

        if not mask.any():
            return mask * 255

        # Kernel: ~0.8 % of the shorter image dimension, always odd
        k = max(5, int(min(h, w) * 0.008) | 1)
        el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

        # 1. Opening: erode then dilate — removes thin shadow protrusions
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, el)

        # 2. Largest connected component only
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if num_labels > 1:
            largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            mask = (labels == largest).astype(np.uint8)

        # 3. Closing: dilate then erode — fills small holes in the coral mask
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, el)

        return mask * 255


# ── Preprocessing helpers ──────────────────────────────────────────────────

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]


def _to_tensor(image_bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil = PILImage.fromarray(rgb).resize((INPUT_SIZE, INPUT_SIZE), PILImage.BILINEAR)
    t   = TF.to_tensor(pil)
    return TF.normalize(t, _IMAGENET_MEAN, _IMAGENET_STD)


def mask_to_tensor(mask: np.ndarray) -> torch.Tensor:
    small = cv2.resize(mask, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_NEAREST)
    return torch.from_numpy((small > 0).astype(np.float32)).unsqueeze(0)
