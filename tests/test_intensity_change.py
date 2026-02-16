"""Tests for intensity change detection."""

from __future__ import annotations

import numpy as np

from src.detection.intensity_change import (
    accumulate_heatmap,
    rolling_baseline_change,
    threshold_mask,
)


def test_rolling_baseline_change_produces_output() -> None:
    frames = [np.random.rand(32, 32).astype(np.float32) * 255 for _ in range(10)]
    out = list(rolling_baseline_change(iter(frames)))
    assert len(out) == 10
    for cm, mk, base in out:
        assert cm.shape == (32, 32)
        assert mk.shape == (32, 32)
        assert base.shape == (32, 32)
        assert mk.dtype == np.uint8


def test_accumulate_heatmap() -> None:
    change_frames = [np.ones((16, 16), dtype=np.float32) * i for i in range(5)]
    hm = accumulate_heatmap(iter(change_frames))
    assert hm.shape == (16, 16)
    assert np.allclose(hm, 2.0)


def test_threshold_mask() -> None:
    heatmap = np.array([[0.1, 0.5, 0.9], [0.2, 0.6, 1.0]])
    mask = threshold_mask(heatmap, percentile=50.0)
    assert mask.dtype == np.uint8
    assert np.sum(mask > 0) >= 1
