"""
Legacy entry point for CLI usage.
For the main application, use: python run.py
"""

from detector import YOLODetector
from tracker import ByteTrackerWrapper
from pipeline import run_pipeline
from config import DEFAULT_MODEL_PATH

def main():
    detector = YOLODetector(DEFAULT_MODEL_PATH)
    tracker = ByteTrackerWrapper()
    run_pipeline("data/Inference-1.mp4", detector, tracker)

if __name__ == "__main__":
    main()
