"""
Centralized configuration for Traffic Monitoring System.
"""

import os
import numpy as np

# ============================================================
# PATHS
# ============================================================

# Base directory (src folder)
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SRC_DIR)

# Model paths
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
DEFAULT_MODEL_PATH = os.path.join(MODEL_DIR, "yolov8n.onnx")  # Custom 11-class nano model (better mAP)

# Output paths
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")
DEFAULT_OUTPUT_PATH = os.path.join(OUTPUT_DIR, "annotated_output.mp4")

# Data paths
DATA_DIR = os.path.join(PROJECT_DIR, "data")

# ============================================================
# CLASS CONFIGURATION
# ============================================================

CLASS_NAMES = [
    "Auto Rickshaw", "Bus", "CNG Tempo", "Cycle Rickshaw", 
    "Jeep SUV", "Microbus", "Minibus", 
    "Motorcycle", "Private Sedan Car", "Trailer", "Truck"
]

NUM_CLASSES = len(CLASS_NAMES)

# Pre-computed colors for each class (cached)
def _generate_colors(n):
    """Generate deterministic colors for classes."""
    colors = []
    for i in range(n):
        np.random.seed(i)
        color = tuple(int(x) for x in np.random.randint(0, 255, 3))
        colors.append(color)
    return colors

CLASS_COLORS = _generate_colors(NUM_CLASSES)

def get_color(idx):
    """Get cached color for class index."""
    idx = max(0, min(idx, NUM_CLASSES - 1))
    return CLASS_COLORS[idx]

def get_class_name(idx):
    """Get class name for index with bounds checking."""
    idx = max(0, min(idx, NUM_CLASSES - 1))
    return CLASS_NAMES[idx]

# ============================================================
# DETECTOR CONFIGURATION
# ============================================================

DETECTOR_CONFIG = {
    "input_size": (640, 640),
    "conf_threshold": 0.30,    # Raised to reduce false positives
    "iou_threshold": 0.45,
}

# ============================================================
# TRACKER CONFIGURATION
# ============================================================

TRACKER_CONFIG = {
    "fps": 30,
    "track_thresh": 0.30,     # Match detector conf_threshold
    "match_thresh": 0.8,      # IoU threshold for matching
    "low_thresh": 0.1,        # Low confidence threshold
    "max_age": 10,            # Reduced from 30 to limit ghost boxes
    "n_init": 2,              # Hits to confirm track
}

# ============================================================
# PIPELINE CONFIGURATION
# ============================================================

PIPELINE_CONFIG = {
    "capture_queue_size": 5,
    "detection_queue_size": 3,
    "preserve_aspect_ratio": False,  # Disabled for faster resize
}

# ============================================================
# GUI CONFIGURATION
# ============================================================

GUI_CONFIG = {
    "refresh_rate_ms": 33,    # ~30 FPS GUI refresh
    "window_min_width": 1200,
    "window_min_height": 800,
}
