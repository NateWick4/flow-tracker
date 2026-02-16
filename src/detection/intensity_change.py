"""Intensity change detection using rolling baseline."""

from __future__ import annotations

from typing import Iterator

import cv2
import numpy as np

from src.config import (
    CHANGE_THRESHOLD_PERCENTILE,
    DENOISE_BLUR_KSIZE,
    MORPH_KSIZE,
    ROLLING_BASELINE_ALPHA,
)


def rolling_baseline_change(
    frames: Iterator[np.ndarray],
    *,
    alpha: float = ROLLING_BASELINE_ALPHA,
    blur_ksize: int = DENOISE_BLUR_KSIZE,
    morph_ksize: int = MORPH_KSIZE,
    threshold_percentile: float = CHANGE_THRESHOLD_PERCENTILE,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Compute per-frame change magnitude vs rolling baseline.

    Baseline is updated as: baseline = alpha * baseline + (1 - alpha) * frame.
    Change = |frame - baseline|, denoised.

    Args:
        frames: Iterator of grayscale frames (float or uint8).
        alpha: EMA smoothing factor (higher = slower baseline update).
        blur_ksize: Gaussian blur kernel size for denoising.
        morph_ksize: Morphology kernel size for cleanup.
        threshold_percentile: Percentile for binary mask.

    Yields:
        (change_magnitude_float, binary_mask, baseline) per frame.
    """
    baseline: np.ndarray | None = None
    k_blur = blur_ksize | 1
    k_morph = morph_ksize | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_morph, k_morph))

    for frame in frames:
        f = frame.astype(np.float32)
        if baseline is None:
            baseline = f.copy()
            change = np.zeros_like(f)
        else:
            change = np.abs(f - baseline)
            baseline = alpha * baseline + (1 - alpha) * f

        change_blur = cv2.GaussianBlur(change, (k_blur, k_blur), 0)
        thresh = np.percentile(change_blur, threshold_percentile)
        mask = (change_blur >= thresh).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        yield change_blur, mask, baseline.copy()


def accumulate_heatmap(
    change_frames: Iterator[np.ndarray],
) -> np.ndarray:
    """Accumulate per-frame change magnitudes into a single heatmap.

    Args:
        change_frames: Iterator of per-frame change magnitude arrays.

    Returns:
        (H, W) array: mean change magnitude over time.
    """
    acc: np.ndarray | None = None
    n = 0
    for cf in change_frames:
        if acc is None:
            acc = cf.astype(np.float64).copy()
        else:
            acc += cf
        n += 1
    if acc is None:
        return np.array([]).reshape(0, 0)
    return (acc / max(1, n)).astype(np.float32)


def threshold_mask(
    heatmap: np.ndarray,
    percentile: float = CHANGE_THRESHOLD_PERCENTILE,
) -> np.ndarray:
    """Threshold heatmap to binary mask."""
    thresh = np.percentile(heatmap, percentile)
    return (heatmap >= thresh).astype(np.uint8) * 255
