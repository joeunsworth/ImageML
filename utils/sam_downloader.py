import sys
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

SAM_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
SAM_FILENAME = "sam_vit_b_01ec64.pth"


def _weights_dir() -> Path:
    if sys.platform == "win32":
        base = Path.home() / "AppData" / "Local" / "CoralAnalyzer"
    else:
        base = Path.home() / ".coral_analyzer"
    base.mkdir(parents=True, exist_ok=True)
    return base


def ensure_sam_weights(progress_callback=None) -> Path:
    """
    Return path to SAM ViT-B weights, downloading if needed.
    progress_callback(bytes_downloaded, total_bytes) is called during download.
    Raises RuntimeError if download fails.
    """
    dest = _weights_dir() / SAM_FILENAME
    if dest.exists() and dest.stat().st_size > 10_000_000:
        return dest

    logger.info("Downloading SAM weights to %s", dest)
    try:
        import requests
        response = requests.get(SAM_URL, stream=True, timeout=60)
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        downloaded = 0
        with open(dest, "wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 256):
                f.write(chunk)
                downloaded += len(chunk)
                if progress_callback:
                    progress_callback(downloaded, total)
    except Exception as exc:
        if dest.exists():
            dest.unlink()
        raise RuntimeError(f"Failed to download SAM weights: {exc}") from exc

    return dest
