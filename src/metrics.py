"""Metrics per ROI: mean change magnitude, % above threshold."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.preprocessing.roi import ROI_GLOBAL, ROI_WINGLET_MID, ROI_WINGLET_TOP, extract_roi


def roi_metrics(
    change_mag: np.ndarray,
    mask: np.ndarray,
    rois: dict[str, list[int]],
) -> dict[str, dict[str, float]]:
    """Compute metrics for each ROI.

    Args:
        change_mag: (H, W) float change magnitude.
        mask: (H, W) uint8 binary mask.
        rois: Dict mapping ROI name to [x, y, w, h].

    Returns:
        Dict mapping ROI name to {mean_change, pct_above_threshold}.
    """
    result: dict[str, dict[str, float]] = {}
    for name, roi in rois.items():
        try:
            cm = extract_roi(change_mag, roi)
            mk = extract_roi(mask, roi)
        except (IndexError, ValueError):
            result[name] = {"mean_change": 0.0, "pct_above_threshold": 0.0}
            continue

        total = cm.size
        mean_change = float(np.mean(cm)) if total > 0 else 0.0
        above = int(np.sum(mk > 0))
        pct = 100.0 * above / total if total > 0 else 0.0
        result[name] = {
            "mean_change": mean_change,
            "pct_above_threshold": pct,
        }
    return result


def frame_metrics_sequence(
    change_mags: list[np.ndarray],
    masks: list[np.ndarray],
    rois: dict[str, list[int]],
) -> dict[str, list[dict[str, float]]]:
    """Compute per-frame metrics for each ROI.

    Args:
        change_mags: List of per-frame change magnitude arrays.
        masks: List of per-frame binary masks.
        rois: Dict mapping ROI name to [x, y, w, h].

    Returns:
        Dict mapping ROI name to list of per-frame metric dicts.
    """
    roi_names = list(rois.keys())
    out: dict[str, list[dict[str, float]]] = {n: [] for n in roi_names}
    for cm, mk in zip(change_mags, masks):
        m = roi_metrics(cm, mk, rois)
        for n in roi_names:
            out[n].append(m.get(n, {"mean_change": 0.0, "pct_above_threshold": 0.0}))
    return out


def summarize_metrics(
    per_frame: dict[str, list[dict[str, float]]],
) -> dict[str, dict[str, Any]]:
    """Summarize per-frame metrics into mean/std per ROI."""
    result: dict[str, dict[str, Any]] = {}
    for roi_name, frames in per_frame.items():
        if not frames:
            result[roi_name] = {"mean_change_mean": 0.0, "pct_above_mean": 0.0}
            continue
        mc = [f["mean_change"] for f in frames]
        pct = [f["pct_above_threshold"] for f in frames]
        result[roi_name] = {
            "mean_change_mean": float(np.mean(mc)),
            "mean_change_std": float(np.std(mc)),
            "pct_above_mean": float(np.mean(pct)),
            "pct_above_std": float(np.std(pct)),
        }
    return result
