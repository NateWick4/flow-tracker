"""ROI selection and configuration."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    import numpy as np

ROI_GLOBAL = "plate"
ROI_WINGLET_MID = "winglet_mid"
ROI_WINGLET_TOP = "winglet_top"


def load_roi_config(path: str | Path) -> dict[str, list[int]]:
    """Load ROI config from YAML.

    Expected format:
        plate: [x, y, w, h]
        winglet_mid: [x, y, w, h]
        winglet_top: [x, y, w, h]

    Args:
        path: Path to YAML file.

    Returns:
        Dict mapping ROI names to [x, y, w, h].
    """
    path = Path(path)
    if not path.exists():
        return {}

    with open(path) as f:
        data: dict[str, Any] = yaml.safe_load(f) or {}

    result: dict[str, list[int]] = {}
    for key in (ROI_GLOBAL, ROI_WINGLET_MID, ROI_WINGLET_TOP):
        val = data.get(key)
        if isinstance(val, (list, tuple)) and len(val) == 4:
            result[key] = [int(v) for v in val]
    return result


def save_roi_config(path: str | Path, rois: dict[str, list[int]]) -> None:
    """Save ROI config to YAML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(rois, f, default_flow_style=False, sort_keys=False)


def extract_roi(
    frame: "np.ndarray",
    roi: list[int],
) -> "np.ndarray":
    """Extract ROI region from frame.

    Args:
        frame: (H, W) or (H, W, C) array.
        roi: [x, y, w, h].

    Returns:
        Cropped region.
    """
    x, y, w, h = roi
    return frame[int(y) : int(y + h), int(x) : int(x + w)].copy()


def create_empty_config_template(path: str | Path, width: int, height: int) -> None:
    """Create an empty ROI config with plate = full frame."""
    rois = {
        ROI_GLOBAL: [0, 0, width, height],
        ROI_WINGLET_MID: [0, 0, width // 4, height // 4],
        ROI_WINGLET_TOP: [0, 0, width // 4, height // 4],
    }
    save_roi_config(path, rois)


def interactive_roi_selector(
    frame: "np.ndarray",
    output_path: str | Path,
) -> dict[str, list[int]]:
    """Draw ROIs interactively on a frame and save config.

    Instructions: Click and drag for each ROI. Keys: n=next, r=reset current, q=quit.
    Order: plate, winglet_mid, winglet_top.

    Args:
        frame: Grayscale or BGR frame (will be displayed).
        output_path: Path to save YAML config.

    Returns:
        Dict mapping ROI names to [x, y, w, h].
    """
    import cv2
    import numpy as np

    names = [ROI_GLOBAL, ROI_WINGLET_MID, ROI_WINGLET_TOP]
    rois: dict[str, list[int]] = {}
    idx = [0]
    start_pt = [None]
    end_pt = [None]
    display = frame.copy()
    if len(display.shape) == 2:
        display = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)

    def _draw():
        out = display.copy()
        for name, r in rois.items():
            x, y, w, h = r
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                out, name, (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1,
            )
        if start_pt[0] is not None and end_pt[0] is not None:
            x1, y1 = start_pt[0]
            x2, y2 = end_pt[0]
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(
            out, f"Draw {names[idx[0]]} (n=next r=reset q=quit)",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
        )
        return out

    def _on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            start_pt[0] = (x, y)
            end_pt[0] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and flags == cv2.EVENT_FLAG_LBUTTON:
            end_pt[0] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            end_pt[0] = (x, y)
            if start_pt[0] and end_pt[0]:
                x1, y1 = start_pt[0]
                x2, y2 = end_pt[0]
                x, w = min(x1, x2), abs(x2 - x1)
                y, h = min(y1, y2), abs(y2 - y1)
                if w > 2 and h > 2:
                    rois[names[idx[0]]] = [x, y, w, h]
                start_pt[0] = None
                end_pt[0] = None

    cv2.namedWindow("ROI Selector")
    cv2.setMouseCallback("ROI Selector", _on_mouse)

    while True:
        cv2.imshow("ROI Selector", _draw())
        k = cv2.waitKey(20) & 0xFF
        if k == ord("q"):
            break
        if k == ord("n") and idx[0] < len(names) - 1:
            idx[0] += 1
        if k == ord("r") and names[idx[0]] in rois:
            del rois[names[idx[0]]]

    cv2.destroyAllWindows()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    save_roi_config(output_path, rois)
    return rois
