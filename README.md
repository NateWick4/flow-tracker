# Flow Tracker

Detect rapidly changing intensity from winglets on flags across a 3D printing bed. Produces heatmaps and metrics for refinement.

## Setup

```bash
cd flow-tracker
pip install -e .
```

## How to Run

### 1. Prepare input

Place video(s) in `data/raw/` (or use any folder). Supported: `.mp4`, `.avi`, `.mov`.

### 2. Draw ROIs (first run or new angle)

Because winglets may appear at different positions depending on camera angle, draw ROIs on a frame:

```bash
python -m src.cli draw-roi data/raw/your_video.mp4 -o roi_config.yaml
```

- Click and drag to draw each ROI in order: plate, winglet_mid, winglet_top.
- Press `n` to move to next ROI, `r` to reset current, `q` to quit and save.

### 3. Run detection

```bash
python -m src.cli run data/raw --output outputs --fps 15 --stabilize
```

- `--stabilize` / `-s`: Enable camera stabilization (recommended if camera drifts).
- `--fps 15`: Downsample to 15 FPS for faster processing.
- `--roi-config roi_config.yaml`: Path to ROI config (default: roi_config.yaml).

### 4. Outputs

| Path | Description |
|------|-------------|
| `outputs/overlays/<name>_overlay.mp4` | Video with heatmap + ROI overlay |
| `outputs/masks/<name>_mask.mp4` | Binary mask video |
| `outputs/heatmaps/<name>_heatmap.png` | Mean change heatmap |
| `outputs/metrics/<name>.csv` | Per-frame metrics per ROI |
| `outputs/metrics/<name>_summary.json` | Summarized metrics |
| `outputs/metrics/<name>_roi_config.yaml` | ROI config used |

## ROI Config Format

```yaml
plate: [x, y, w, h]       # Full bed
winglet_mid: [x, y, w, h] # Mid region
winglet_top: [x, y, w, h] # Top region
```

## Pipeline

1. **Video I/O** – Read frames, optional FPS downsampling.
2. **Stabilization** – ORB + RANSAC homography (optional).
3. **Rolling baseline** – EMA baseline; change = |frame - baseline|.
4. **Heatmap** – Mean change magnitude over time.
5. **Metrics** – Per-ROI: mean change, % pixels above threshold.
