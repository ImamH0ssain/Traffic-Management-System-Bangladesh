"""
Traffic Monitoring System
=========================

A real-time vehicle detection and tracking system using YOLOv8 and ByteTrack.

Components:
- detector: ONNX-based YOLOv8 inference
- tracker: ByteTrack with Kalman filter
- pipeline: Multi-threaded processing engine
- gui: PyQt5 graphical interface
"""

from .config import CLASS_NAMES, get_color, get_class_name
from .detector import YOLODetector
from .tracker import ByteTrackerWrapper
from .pipeline import PipelineEngine, run_pipeline

__version__ = "1.0.0"
__author__ = "Imam H"

__all__ = [
    "YOLODetector",
    "ByteTrackerWrapper", 
    "PipelineEngine",
    "run_pipeline",
    "CLASS_NAMES",
    "get_color",
    "get_class_name",
]
