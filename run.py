#!/usr/bin/env python3
"""
Traffic Monitoring System - Entry Point
========================================

Run this script to launch the GUI application.

Usage:
    python run.py          # Launch GUI
    python run.py --cli    # Run CLI mode with default video
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))


def main():
    if "--cli" in sys.argv:
        # CLI mode
        from src.detector import YOLODetector
        from src.tracker import ByteTrackerWrapper
        from src.pipeline import run_pipeline
        from src.config import DEFAULT_MODEL_PATH
        
        video_path = sys.argv[sys.argv.index("--cli") + 1] if len(sys.argv) > sys.argv.index("--cli") + 1 else "data/video.mp4"
        
        detector = YOLODetector(DEFAULT_MODEL_PATH)
        tracker = ByteTrackerWrapper()
        run_pipeline(video_path, detector, tracker)
    else:
        # GUI mode
        from src.gui import main as gui_main
        gui_main()


if __name__ == "__main__":
    main()
