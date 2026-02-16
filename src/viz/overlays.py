"""Heatmap and overlay visualization."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.preprocessing.roi import ROI_GLOBAL, ROI_WINGLET_MID, ROI_WINGLET_TOP


def heatmap_to_colormap(heatmap: np.ndarray) -> np.ndarray:
    """Convert float heatmap to BGR colormap (jet)."""
    h = np.clip(heatmap, 0, None)
    if h.size == 0:
        return np.array([]).reshape(0, 0, 3)
    h_norm = (h - h.min()) / (h.max() - h.min() + 1e-8)
    h_uint8 = (h_norm * 255).astype(np.uint8)
    cm = cv2.applyColorMap(h_uint8, cv2.COLORMAP_JET)
    return cm


def overlay_heatmap_on_frame(
    frame: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Overlay heatmap (BGR colormap) on frame."""
    if len(frame.shape) == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    h_colored = heatmap_to_colormap(heatmap)
    if h_colored.shape[:2] != frame.shape[:2]:
        h_colored = cv2.resize(
            h_colored, (frame.shape[1], frame.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
    blended = cv2.addWeighted(frame, 1 - alpha, h_colored, alpha, 0)
    return blended


def draw_roi_rectangles(
    frame: np.ndarray,
    rois: dict[str, list[int]],
) -> np.ndarray:
    """Draw ROI rectangles and labels on frame."""
    out = frame.copy()
    if len(out.shape) == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    colors = {
        ROI_GLOBAL: (0, 255, 0),
        ROI_WINGLET_MID: (255, 165, 0),
        ROI_WINGLET_TOP: (0, 165, 255),
    }
    for name, (x, y, w, h) in rois.items():
        c = colors.get(name, (255, 255, 255))
        cv2.rectangle(out, (x, y), (x + w, y + h), c, 2)
        cv2.putText(
            out, name, (x, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 1,
        )
    return out


def save_heatmap_png(
    heatmap: np.ndarray,
    path: str | Path,
    *,
    title: str = "Intensity change heatmap",
) -> None:
    """Save heatmap as standalone PNG."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    if heatmap.size > 0:
        im = ax.imshow(heatmap, cmap="jet", interpolation="bilinear")
        plt.colorbar(im, ax=ax, label="Change magnitude")
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_overlay_frame(
    frame: np.ndarray,
    heatmap: np.ndarray,
    rois: dict[str, list[int]],
    path: str | Path,
) -> None:
    """Save single frame with heatmap and ROI overlay."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    overlayed = overlay_heatmap_on_frame(frame, heatmap)
    overlayed = draw_roi_rectangles(overlayed, rois)
    cv2.imwrite(str(path), overlayed)


def write_overlay_video(
    frames: list[np.ndarray],
    heatmaps: list[np.ndarray],
    rois: dict[str, list[int]],
    path: str | Path,
    fps: float = 15.0,
) -> None:
    """Write overlay video (frame + heatmap + ROI)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not frames or not heatmaps:
        return
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    for frame, hm in zip(frames, heatmaps):
        ov = overlay_heatmap_on_frame(frame, hm)
        ov = draw_roi_rectangles(ov, rois)
        writer.write(ov)
    writer.release()


def write_mask_video(
    masks: list[np.ndarray],
    path: str | Path,
    fps: float = 15.0,
) -> None:
    """Write mask video (grayscale → BGR for display)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not masks:
        return
    h, w = masks[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    for m in masks:
        bgr = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
        writer.write(bgr)
    writer.release()
