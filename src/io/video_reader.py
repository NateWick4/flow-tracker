"""Video I/O and frame sampling."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


def read_frames(
    path: str | Path,
    *,
    fps: float | None = None,
    resize: tuple[int, int] | None = None,
    grayscale: bool = True,
) -> Iterator[np.ndarray]:
    """Read frames from a video file.

    Args:
        path: Path to video file.
        fps: Target FPS; downsample if source FPS is higher. None = use source FPS.
        resize: (width, height) to resize each frame. None = keep original size.
        grayscale: If True, convert to grayscale.

    Yields:
        Frames as numpy arrays (H, W) or (H, W, 3).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")

    cap = cv2.VideoCapture(str(path))
    try:
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if src_fps <= 0:
            src_fps = 30.0
        frame_interval = 1.0 if fps is None else max(1, int(round(src_fps / fps)))
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % frame_interval == 0:
                if grayscale:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if resize is not None:
                    frame = cv2.resize(
                        frame, resize, interpolation=cv2.INTER_LINEAR
                    )
                yield frame
            frame_idx += 1
    finally:
        cap.release()


def get_video_info(path: str | Path) -> dict:
    """Return video metadata.

    Returns:
        Dict with keys: width, height, fps, frame_count, duration_sec.
    """
    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    try:
        return {
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": cap.get(cv2.CAP_PROP_FPS) or 30.0,
            "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "duration_sec": cap.get(cv2.CAP_PROP_FRAME_COUNT)
            / max(1e-6, cap.get(cv2.CAP_PROP_FPS) or 30),
        }
    finally:
        cap.release()


def frames_to_array(
    path: str | Path,
    *,
    fps: float | None = None,
    resize: tuple[int, int] | None = None,
    max_frames: int | None = None,
) -> np.ndarray:
    """Load all frames into a single array (N, H, W).

    Args:
        path: Path to video.
        fps: Downsample FPS. None = use source FPS.
        resize: (width, height). None = keep original.
        max_frames: Stop after N frames. None = load all.

    Returns:
        Array of shape (N, H, W), float32 in [0, 255].
    """
    frames: list[np.ndarray] = []
    for i, f in enumerate(read_frames(path, fps=fps, resize=resize)):
        if max_frames is not None and i >= max_frames:
            break
        frames.append(f.astype(np.float32))
    if not frames:
        return np.array([]).reshape(0, 0, 0)
    return np.stack(frames)
