"""Frame stabilization via ORB + RANSAC homography."""

from __future__ import annotations

from typing import Iterator

import cv2
import numpy as np

from src.config import STAB_ORB_FEATURES, STAB_MIN_MATCH_RATIO, STAB_RANSAC_REPROJ_THRESH


def compute_homography(
    src: np.ndarray,
    ref: np.ndarray,
    *,
    n_features: int = STAB_ORB_FEATURES,
    min_match_ratio: float = STAB_MIN_MATCH_RATIO,
    ransac_thresh: float = STAB_RANSAC_REPROJ_THRESH,
) -> np.ndarray | None:
    """Compute homography from src to ref using ORB + RANSAC.

    Args:
        src: Current frame (grayscale).
        ref: Reference frame (grayscale).
        n_features: Max ORB features.
        min_match_ratio: Min ratio of good matches to total.
        ransac_thresh: RANSAC reprojection threshold in pixels.

    Returns:
        3x3 homography matrix, or None if too few matches.
    """
    orb = cv2.ORB_create(nfeatures=n_features)
    kp1, desc1 = orb.detectAndCompute(src, None)
    kp2, desc2 = orb.detectAndCompute(ref, None)
    if desc1 is None or desc2 is None:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = matcher.knnMatch(desc1, desc2, k=2)
    good: list[cv2.DMatch] = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)

    if len(good) < min_match_ratio * min(len(kp1), len(kp2)):
        return None

    pts_src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts_ref = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(
        pts_src, pts_ref, cv2.RANSAC, ransac_thresh
    )
    return H


def stabilize_frames(
    frames: Iterator[np.ndarray],
    *,
    reference_frame: np.ndarray | None = None,
) -> Iterator[np.ndarray]:
    """Align each frame to the reference (or first frame).

    Args:
        frames: Iterator of grayscale frames.
        reference_frame: Fixed reference. None = use first frame as ref.

    Yields:
        Warped frames aligned to reference.
    """
    ref: np.ndarray | None = reference_frame
    for frame in frames:
        if ref is None:
            ref = frame.copy()
            yield frame
            continue
        H = compute_homography(frame, ref)
        if H is not None:
            h, w = frame.shape[:2]
            warped = cv2.warpPerspective(
                frame, H, (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            yield warped
        else:
            yield frame
