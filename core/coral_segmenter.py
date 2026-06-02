import logging
import numpy as np
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

SAM_WEIGHTS_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
SAM_WEIGHTS_NAME = "sam_vit_b_01ec64.pth"


class CoralSegmenter:
    def __init__(self, weights_path: Path):
        self.weights_path = weights_path
        self.predictor = None
        self._image_set = False

    def load_model(self) -> bool:
        try:
            from segment_anything import sam_model_registry, SamPredictor
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
            sam = sam_model_registry["vit_b"](checkpoint=str(self.weights_path))
            sam.to(device)
            self.predictor = SamPredictor(sam)
            logger.info("SAM ViT-B loaded on %s", device)
            return True
        except Exception as exc:
            logger.error("Failed to load SAM: %s", exc)
            return False

    @property
    def ready(self) -> bool:
        return self.predictor is not None

    def set_image(self, image_rgb: np.ndarray) -> bool:
        """Compute image embeddings (slow, ~5-15 s on CPU)."""
        if not self.ready:
            return False
        try:
            self.predictor.set_image(image_rgb)
            self._image_set = True
            return True
        except Exception as exc:
            logger.error("SAM set_image failed: %s", exc)
            self._image_set = False
            return False

    def predict(
        self,
        points: list[tuple[int, int]],
        labels: list[int],
        box: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """
        Segment from point prompts.
        points: list of (x, y) in image pixels
        labels: 1 = positive (coral), 0 = negative (background)
        Returns best-scoring boolean mask, or None on failure.
        """
        if not self.ready or not self._image_set or not points:
            return None
        try:
            pts = np.array(points, dtype=np.float32)
            lbls = np.array(labels, dtype=np.int32)
            masks, scores, _ = self.predictor.predict(
                point_coords=pts,
                point_labels=lbls,
                box=box,
                multimask_output=True,
            )
            best = int(np.argmax(scores))
            return masks[best].astype(bool)
        except Exception as exc:
            logger.error("SAM predict failed: %s", exc)
            return None
