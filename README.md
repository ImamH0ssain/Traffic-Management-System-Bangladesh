# Traffic Monitoring System

Real-time vehicle detection and tracking using YOLOv8 and ByteTrack.

## Features

- **11-class vehicle detection**: Auto Rickshaw, Bus, CNG Tempo, Cycle Rickshaw, Jeep SUV, Microbus, Minibus, Motorcycle, Private Sedan Car, Trailer, Truck
- **Real-time tracking**: ByteTrack with Kalman filter smoothing
- **Multi-threaded pipeline**: Separate capture, detection, and tracking threads
- **PyQt5 GUI**: Live video display with metrics and class counts
- **Video output**: Annotated video saved to `outputs/`

## Requirements

- Python 3.8+
- Windows/Linux/macOS

## Installation

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
.\venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### GPU Acceleration (Optional)

For maximum performance, install NVIDIA GPU drivers:
- **CUDA Toolkit** (11.x or 12.x)
- **cuDNN** (matching CUDA version)
- **TensorRT** (optional, for best performance)

The system automatically detects and uses available GPU acceleration.

## Usage

### GUI Mode (Recommended)
```bash
python run.py
```

### CLI Mode
```bash
python run.py --cli data/Inference-1.mp4
```

## Project Structure

```
├── run.py              # Entry point
├── src/
│   ├── config.py       # Centralized configuration
│   ├── detector.py     # YOLOv8 ONNX inference
│   ├── tracker.py      # ByteTrack implementation
│   ├── pipeline.py     # Multi-threaded engine
│   └── gui.py          # PyQt5 interface
├── models/
│   └── yolov8n.onnx    # Custom trained model (11 classes)
├── data/               # Input videos
└── outputs/            # Annotated output videos
```

## Configuration

Edit `src/config.py` to adjust:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `conf_threshold` | 0.30 | Detection confidence threshold |
| `iou_threshold` | 0.45 | NMS IoU threshold |
| `max_age` | 10 | Frames to keep lost tracks |

## Performance

| Metric | Value |
|--------|-------|
| Model | YOLOv8n (custom) |
| Inference | ONNX Runtime (CPU/GPU) |
| FPS | ~5-6 (CPU), ~Real time (GPU) |

## Author

Md Imam Hossain
email: imam.hossain5@northsouth.edu
