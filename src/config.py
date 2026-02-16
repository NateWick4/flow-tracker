"""Global constants and default parameters."""

from pathlib import Path

DEFAULT_INPUT_DIR = Path("data/raw")
DEFAULT_OUTPUT_DIR = Path("outputs")
DEFAULT_ROI_CONFIG = Path("roi_config.yaml")

# Rolling baseline
ROLLING_BASELINE_WINDOW = 30  # frames
ROLLING_BASELINE_ALPHA = 0.1  # EMA: baseline = alpha*prev + (1-alpha)*frame

# Detection
CHANGE_THRESHOLD_PERCENTILE = 95.0  # percentile for binary mask
DENOISE_BLUR_KSIZE = 5
MORPH_KSIZE = 3

# Stabilization
STAB_ORB_FEATURES = 2000
STAB_MIN_MATCH_RATIO = 0.15
STAB_RANSAC_REPROJ_THRESH = 5.0
