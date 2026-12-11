"""AI subject matting with a small CPU ONNX model (MODNet).

Used only for photographic subjects (see the router in
``background_remover``): MODNet is a portrait-matting model, so on flat
patterns it can hallucinate or return an empty matte. Degenerate output
raises ``ValueError`` and the caller falls back to the deterministic
artwork engine. The bundled weights are the Apache-2.0 Xenova MODNet ONNX
build; see ``stockpixel/engine/models/README.md``.
"""

from typing import Optional

import cv2
import numpy as np

from stockpixel.config import MODELS_DIR, NUM_THREADS
from stockpixel.engine.onnx_engine import OnnxEngine
from stockpixel.utils.logger import logger

MODNET_MODEL_PATH = MODELS_DIR / "modnet.onnx"
MODNET_MIN_DIMENSION = 512

_engine: Optional[OnnxEngine] = None


def _get_engine() -> OnnxEngine:
    """Returns the cached MODNet session, loading it on first use."""
    global _engine
    if _engine is None:
        if not MODNET_MODEL_PATH.is_file():
            raise FileNotFoundError(f"MODNet model not bundled: {MODNET_MODEL_PATH}")
        _engine = OnnxEngine(MODNET_MODEL_PATH, num_threads=NUM_THREADS)
    return _engine


def _guided_filter(guide: np.ndarray, p: np.ndarray, radius_px: int, eps: float) -> np.ndarray:
    """Guided filter (He et al.) aligning alpha ``p`` to guide edges.

    Args:
        guide: Grayscale guide image, float32 in [0, 1].
        p: Input alpha, float32 in [0, 1], same shape as ``guide``.
        radius_px: Box filter radius.
        eps: Regularization; larger values smooth more.

    Returns:
        Filtered alpha, float32 in [0, 1].
    """
    ksize = (2 * int(radius_px) + 1, 2 * int(radius_px) + 1)

    def box(x: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(x, -1, ksize, normalize=True, borderType=cv2.BORDER_DEFAULT)

    mean_i = box(guide)
    mean_p = box(p)
    mean_ip = box(guide * p)
    mean_ii = box(guide * guide)
    cov_ip = mean_ip - mean_i * mean_p
    var_i = mean_ii - mean_i * mean_i
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    q = box(a) * guide + box(b)
    return np.clip(q, 0.0, 1.0).astype(np.float32)


def predict_alpha(small_rgb: np.ndarray, feather: int = 2) -> np.ndarray:
    """Predicts a refined alpha matte for a working-resolution RGB array.

    The model runs at a reduced size (min dimension 512, multiples of 32);
    the coarse alpha is upsampled and guided-filtered against the full
    working-resolution image so edges snap to real image boundaries.

    Args:
        small_rgb: uint8 RGB array (H, W, 3) at segmentation resolution.
        feather: UI edge-softness (0-6); larger values widen the guided
            filter radius slightly.

    Returns:
        float32 alpha in [0, 1] with the same HxW as ``small_rgb``.

    Raises:
        FileNotFoundError: If the model file is not bundled.
        ValueError: If the model returns a degenerate (empty/full) matte.
    """
    engine = _get_engine()
    height, width = small_rgb.shape[:2]

    scale = MODNET_MIN_DIMENSION / float(min(width, height))
    new_w = max(32, int(round(width * scale / 32)) * 32)
    new_h = max(32, int(round(height * scale / 32)) * 32)
    resized = cv2.resize(small_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    tensor = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
    tensor = np.transpose(tensor, (2, 0, 1))[np.newaxis].astype(np.float32)

    raw = engine.run(tensor)
    coarse = raw[0, 0].astype(np.float32) if raw.ndim == 4 else raw.astype(np.float32)
    alpha = np.clip(coarse, 0.0, 1.0)
    if float(alpha.max()) < 0.05 or float(alpha.min()) > 0.95:
        raise ValueError(
            f"Degenerate MODNet matte (min={float(alpha.min()):.3f}, "
            f"max={float(alpha.max()):.3f}); falling back to artwork engine"
        )

    if alpha.shape != (height, width):
        alpha = cv2.resize(alpha, (width, height), interpolation=cv2.INTER_LINEAR)
    if float((alpha > 0.5).mean()) < 0.005:
        raise ValueError(
            "MODNet matte has almost no confident foreground; "
            "falling back to artwork engine"
        )

    guide = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    radius = int(3 + max(0, min(6, int(feather))))
    alpha = _guided_filter(guide, alpha, radius_px=radius, eps=2e-3)
    alpha[alpha < 0.02] = 0.0
    alpha[alpha > 0.98] = 1.0
    logger.info(
        f"MODNet matte: {width}x{height} working res, "
        f"model input {new_w}x{new_h}, opaque_share={float((alpha > 0.5).mean()):.3f}"
    )
    return alpha.astype(np.float32)
