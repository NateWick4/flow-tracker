"""CLI entry point for flow-tracker."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import typer

from src.config import DEFAULT_INPUT_DIR, DEFAULT_OUTPUT_DIR, DEFAULT_ROI_CONFIG
from src.detection.intensity_change import (
    accumulate_heatmap,
    rolling_baseline_change,
)
from src.io.video_reader import get_video_info, read_frames
from src.metrics import frame_metrics_sequence, summarize_metrics
from src.preprocessing.roi import (
    create_empty_config_template,
    interactive_roi_selector,
    load_roi_config,
)
from src.preprocessing.stabilize import stabilize_frames
from src.viz.overlays import (
    save_heatmap_png,
    save_overlay_frame,
    write_mask_video,
    write_overlay_video,
)

app = typer.Typer(help="Detect winglet intensity changes in 3D printing bed videos")


def _collect_video_paths(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path] if input_path.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv") else []
    return list(input_path.glob("*.mp4")) + list(input_path.glob("*.avi")) + list(input_path.glob("*.mov"))


def _run_pipeline(
    video_path: Path,
    output_dir: Path,
    roi_config_path: Path,
    fps: float,
    stabilize: bool,
) -> None:
    info = get_video_info(video_path)
    width, height = info["width"], info["height"]
    src_fps = info["fps"]

    rois = load_roi_config(roi_config_path)
    if not rois:
        roi_config_path = output_dir / "roi_config.yaml"
        create_empty_config_template(roi_config_path, width, height)
        rois = load_roi_config(roi_config_path)

    frames = list(read_frames(video_path, fps=fps, grayscale=True))
    if stabilize and frames:
        ref = frames[0]
        frames = list(stabilize_frames(iter(frames), reference_frame=ref))

    change_iter = rolling_baseline_change(iter(frames))
    change_mags: list = []
    masks: list = []
    for cm, mk, _ in change_iter:
        change_mags.append(cm)
        masks.append(mk)

    heatmap = accumulate_heatmap(iter(change_mags))
    per_frame_metrics = frame_metrics_sequence(change_mags, masks, rois)
    summary = summarize_metrics(per_frame_metrics)

    name = video_path.stem
    overlays_dir = output_dir / "overlays"
    masks_dir = output_dir / "masks"
    metrics_dir = output_dir / "metrics"
    heatmaps_dir = output_dir / "heatmaps"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    heatmaps_dir.mkdir(parents=True, exist_ok=True)

    out_fps = fps if fps else min(15.0, src_fps)
    write_overlay_video(frames, change_mags, rois, overlays_dir / f"{name}_overlay.mp4", fps=out_fps)
    write_mask_video(masks, masks_dir / f"{name}_mask.mp4", fps=out_fps)
    save_heatmap_png(heatmap, heatmaps_dir / f"{name}_heatmap.png", title=f"{name} intensity change")
    mid = len(frames) // 2
    if frames and change_mags:
        save_overlay_frame(
            frames[mid], change_mags[mid], rois,
            overlays_dir / f"{name}_frame_{mid}.png",
        )

    with open(metrics_dir / f"{name}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    with open(metrics_dir / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        headers = ["frame"]
        for roi_name in per_frame_metrics:
            headers.extend([f"{roi_name}_mean_change", f"{roi_name}_pct_above"])
        w.writerow(headers)
        for i, _ in enumerate(change_mags):
            row = [i]
            for roi_name, metrics_list in per_frame_metrics.items():
                m = metrics_list[i] if i < len(metrics_list) else {}
                row.append(m.get("mean_change", 0))
                row.append(m.get("pct_above_threshold", 0))
            w.writerow(row)

    if roi_config_path.exists():
        shutil.copy(roi_config_path, metrics_dir / f"{name}_roi_config.yaml")


@app.command()
def run(
    input_path: Path = typer.Argument(
        DEFAULT_INPUT_DIR,
        help="Input video file or directory of videos",
        path_type=Path,
    ),
    output: Path = typer.Option(
        DEFAULT_OUTPUT_DIR,
        "--output", "-o",
        help="Output directory",
        path_type=Path,
    ),
    fps: float = typer.Option(15.0, "--fps", "-f", help="Target FPS (downsample)"),
    stabilize: bool = typer.Option(False, "--stabilize", "-s", help="Enable stabilization"),
    roi_config: Path = typer.Option(
        DEFAULT_ROI_CONFIG,
        "--roi-config",
        help="Path to ROI YAML config",
        path_type=Path,
    ),
) -> None:
    """Run intensity change detection on video(s)."""
    input_path = input_path.resolve()
    output = output.resolve()
    videos = _collect_video_paths(input_path)
    if not videos:
        typer.echo(f"No videos found in {input_path}")
        raise typer.Exit(1)

    for vp in videos:
        typer.echo(f"Processing {vp.name}...")
        _run_pipeline(vp, output, roi_config, fps, stabilize)
    typer.echo(f"Done. Outputs in {output}")


@app.command()
def draw_roi(
    video_path: Path = typer.Argument(..., help="Video to extract frame from", path_type=Path),
    output_config: Path = typer.Option(
        "roi_config.yaml",
        "--output", "-o",
        help="Output ROI config path",
        path_type=Path,
    ),
    frame_index: int = typer.Option(0, "--frame", "-f", help="Frame index to use"),
) -> None:
    """Interactive ROI selector: draw ROIs on a frame and save config."""
    frames = list(read_frames(video_path, fps=None))
    if not frames:
        typer.echo("No frames in video")
        raise typer.Exit(1)
    idx = min(frame_index, len(frames) - 1)
    frame = frames[idx]
    interactive_roi_selector(frame, output_config)
    typer.echo(f"Saved ROI config to {output_config}")


if __name__ == "__main__":
    app()
