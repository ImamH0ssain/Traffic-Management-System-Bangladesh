import sys
import os
import logging
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QGroupBox, QGridLayout,
    QProgressBar, QStatusBar, QFrame, QSizePolicy, QMessageBox
)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap, QPalette, QColor
import cv2

from .config import (
    CLASS_NAMES, DEFAULT_MODEL_PATH, DEFAULT_OUTPUT_PATH,
    GUI_CONFIG, TRACKER_CONFIG
)
from .pipeline import PipelineEngine, logger
from .detector import YOLODetector
from .tracker import ByteTrackerWrapper


class TrafficMonitorGUI(QMainWindow):
    """PyQt5 GUI for Traffic Monitoring System."""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Traffic Monitor - Regnum Assessment")
        self.setMinimumSize(GUI_CONFIG["window_min_width"], GUI_CONFIG["window_min_height"])
        
        # Pipeline components (lazy load)
        self.detector = None
        self.tracker = None
        self.engine = None
        
        # State
        self.video_path = None
        self.output_path = None  # Let pipeline generate unique filename
        self.model_loaded = False
        
        # Setup UI
        self._setup_ui()
        
        # Update timer
        self.update_timer = QTimer()
        self.update_timer.timeout.connect(self._update_frame)
        
    def _setup_ui(self):
        """Setup the main UI layout."""
        central = QWidget()
        self.setCentralWidget(central)
        
        main_layout = QHBoxLayout(central)
        
        # Left: Video display
        video_frame = QFrame()
        video_frame.setFrameStyle(QFrame.StyledPanel)
        video_frame.setStyleSheet("background-color: #1a1a1a;")
        video_layout = QVBoxLayout(video_frame)
        
        self.video_label = QLabel("Load a video to start")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("color: #888; font-size: 18px;")
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.video_label.setMinimumSize(640, 480)
        video_layout.addWidget(self.video_label)
        
        # Progress bar under video
        self.video_progress = QProgressBar()
        self.video_progress.setMaximum(100)
        self.video_progress.setValue(0)
        self.video_progress.setStyleSheet("""
            QProgressBar { border: 1px solid #555; border-radius: 2px; text-align: center; height: 20px; }
            QProgressBar::chunk { background-color: #4caf50; }
        """)
        video_layout.addWidget(self.video_progress)
        
        main_layout.addWidget(video_frame, stretch=3)
        
        # Right: Controls and metrics
        control_panel = QWidget()
        control_panel.setMaximumWidth(350)
        control_layout = QVBoxLayout(control_panel)
        
        # File controls
        file_group = QGroupBox("Video Input")
        file_layout = QVBoxLayout(file_group)
        
        self.file_label = QLabel("No file selected")
        self.file_label.setWordWrap(True)
        file_layout.addWidget(self.file_label)
        
        browse_btn = QPushButton("Browse Video...")
        browse_btn.clicked.connect(self._browse_video)
        file_layout.addWidget(browse_btn)
        
        control_layout.addWidget(file_group)
        
        # Playback controls
        playback_group = QGroupBox("Playback Controls")
        playback_layout = QHBoxLayout(playback_group)
        
        self.start_btn = QPushButton("▶ Start")
        self.start_btn.setStyleSheet("background-color: #2e7d32; color: white; font-weight: bold; padding: 10px;")
        self.start_btn.clicked.connect(self._start_pipeline)
        self.start_btn.setEnabled(False)
        playback_layout.addWidget(self.start_btn)
        
        self.pause_btn = QPushButton("⏸ Pause")
        self.pause_btn.setStyleSheet("background-color: #f57c00; color: white; font-weight: bold; padding: 10px;")
        self.pause_btn.clicked.connect(self._toggle_pause)
        self.pause_btn.setEnabled(False)
        playback_layout.addWidget(self.pause_btn)
        
        self.stop_btn = QPushButton("⏹ Stop")
        self.stop_btn.setStyleSheet("background-color: #c62828; color: white; font-weight: bold; padding: 10px;")
        self.stop_btn.clicked.connect(self._stop_pipeline)
        self.stop_btn.setEnabled(False)
        playback_layout.addWidget(self.stop_btn)
        
        control_layout.addWidget(playback_group)
        
        # Performance metrics
        metrics_group = QGroupBox("Performance Metrics")
        metrics_layout = QGridLayout(metrics_group)
        
        # FPS
        metrics_layout.addWidget(QLabel("FPS:"), 0, 0)
        self.fps_label = QLabel("0.0")
        self.fps_label.setStyleSheet("font-weight: bold; font-size: 16px; color: #4caf50;")
        metrics_layout.addWidget(self.fps_label, 0, 1)
        
        # CPU
        metrics_layout.addWidget(QLabel("CPU:"), 1, 0)
        self.cpu_bar = QProgressBar()
        self.cpu_bar.setMaximum(100)
        self.cpu_bar.setStyleSheet("""
            QProgressBar { border: 1px solid #555; border-radius: 3px; text-align: center; }
            QProgressBar::chunk { background-color: #2196f3; }
        """)
        metrics_layout.addWidget(self.cpu_bar, 1, 1)
        
        # GPU
        metrics_layout.addWidget(QLabel("GPU:"), 2, 0)
        self.gpu_bar = QProgressBar()
        self.gpu_bar.setMaximum(100)
        self.gpu_bar.setStyleSheet("""
            QProgressBar { border: 1px solid #555; border-radius: 3px; text-align: center; }
            QProgressBar::chunk { background-color: #9c27b0; }
        """)
        metrics_layout.addWidget(self.gpu_bar, 2, 1)
        
        # Frame counter
        metrics_layout.addWidget(QLabel("Frame:"), 3, 0)
        self.frame_label = QLabel("0 / 0")
        self.frame_label.setStyleSheet("font-weight: bold;")
        metrics_layout.addWidget(self.frame_label, 3, 1)
        
        control_layout.addWidget(metrics_group)
        
        # Object counts
        counts_group = QGroupBox("Object Counts")
        counts_layout = QGridLayout(counts_group)
        
        # Total count (prominent)
        counts_layout.addWidget(QLabel("TOTAL:"), 0, 0)
        self.total_label = QLabel("0")
        self.total_label.setStyleSheet("font-weight: bold; font-size: 18px; color: #ffeb3b;")
        counts_layout.addWidget(self.total_label, 0, 1)
        
        # Per-class counts
        self.count_labels = {}
        for i, cls_name in enumerate(CLASS_NAMES):
            label = QLabel(f"{cls_name}:")
            count = QLabel("0")
            count.setStyleSheet("font-weight: bold;")
            counts_layout.addWidget(label, i + 1, 0)
            counts_layout.addWidget(count, i + 1, 1)
            self.count_labels[cls_name] = count
            
        control_layout.addWidget(counts_group)
        
        # Spacer
        control_layout.addStretch()
        
        # Model info
        info_group = QGroupBox("System Info")
        info_layout = QVBoxLayout(info_group)
        
        # Dynamic model name from config
        import os
        model_name = os.path.basename(DEFAULT_MODEL_PATH).replace('.onnx', '').upper()
        info_layout.addWidget(QLabel(f"Model: {model_name} (ONNX)"))
        info_layout.addWidget(QLabel("Tracker: ByteTrack + Kalman"))
        
        # Dynamic device detection
        import onnxruntime as ort
        providers = ort.get_available_providers()
        if "CUDAExecutionProvider" in providers:
            device_str = "GPU (CUDA)"
        elif "TensorrtExecutionProvider" in providers:
            device_str = "GPU (TensorRT)"
        else:
            device_str = "CPU"
        info_layout.addWidget(QLabel(f"Device: {device_str}"))
        
        self.model_status = QLabel("Model: Not loaded")
        self.model_status.setStyleSheet("color: #ff9800;")
        info_layout.addWidget(self.model_status)
        control_layout.addWidget(info_group)
        
        main_layout.addWidget(control_panel, stretch=1)
        
        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready - Load a video to begin")
        
    def _browse_video(self):
        """Open file dialog to select video."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Video", "",
            "Video Files (*.mp4 *.avi *.mkv *.mov);;All Files (*)"
        )
        if path:
            self.video_path = path
            self.file_label.setText(os.path.basename(path))
            self.start_btn.setEnabled(True)
            self.status_bar.showMessage(f"Loaded: {path}")
            
    def _load_models(self):
        """Lazy load detector and tracker."""
        if self.model_loaded:
            return True
            
        self.status_bar.showMessage("Loading YOLOv8s model...")
        self.model_status.setText("Model: Loading...")
        self.model_status.setStyleSheet("color: #2196f3;")
        QApplication.processEvents()
        
        if not os.path.exists(DEFAULT_MODEL_PATH):
            QMessageBox.critical(
                self, "Error",
                f"Model file not found!\n\nExpected: {DEFAULT_MODEL_PATH}\n\nPlease place 'yolov8s.onnx' in the 'models' folder."
            )
            self.model_status.setText("Model: NOT FOUND")
            self.model_status.setStyleSheet("color: #f44336;")
            return False
        
        try:
            self.detector = YOLODetector(DEFAULT_MODEL_PATH)
            self.tracker = ByteTrackerWrapper(**TRACKER_CONFIG)
            self.engine = PipelineEngine(self.detector, self.tracker)
            
            self.model_loaded = True
            self.model_status.setText("Model: Loaded ✓")
            self.model_status.setStyleSheet("color: #4caf50;")
            self.status_bar.showMessage("Model loaded successfully")
            return True
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load model:\n{str(e)}")
            self.model_status.setText("Model: ERROR")
            self.model_status.setStyleSheet("color: #f44336;")
            logger.exception("Model loading failed")
            return False
            
    def _start_pipeline(self):
        """Start the detection pipeline."""
        if not self.video_path:
            return
            
        if not self._load_models():
            return
        
        try:
            self.engine.start(self.video_path, self.output_path)
        except FileNotFoundError as e:
            QMessageBox.critical(self, "Error", str(e))
            return
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to start pipeline:\n{str(e)}")
            return
        
        # Update UI state
        self.start_btn.setEnabled(False)
        self.pause_btn.setEnabled(True)
        self.stop_btn.setEnabled(True)
        self.video_progress.setValue(0)
        
        # Start refresh timer
        self.update_timer.start(GUI_CONFIG["refresh_rate_ms"])
        
        self.status_bar.showMessage("Pipeline running...")
        
    def _toggle_pause(self):
        """Toggle pause/resume."""
        if self.engine is None:
            return
            
        if self.engine.is_paused():
            self.engine.resume()
            self.pause_btn.setText("⏸ Pause")
            self.status_bar.showMessage("Resumed")
        else:
            self.engine.pause()
            self.pause_btn.setText("▶ Resume")
            self.status_bar.showMessage("Paused")
            
    def _stop_pipeline(self):
        """Stop the pipeline."""
        self.update_timer.stop()
        
        if self.engine:
            self.engine.stop()
            
        # Reset UI state
        self.start_btn.setEnabled(True)
        self.pause_btn.setEnabled(False)
        self.pause_btn.setText("⏸ Pause")
        self.stop_btn.setEnabled(False)
        
        # Reset counts
        self.total_label.setText("0")
        for label in self.count_labels.values():
            label.setText("0")
        
        self.video_label.setText("Stopped - Load a video to restart")
        self.status_bar.showMessage(f"Stopped. Output saved to: {self.output_path}")
        
    def _update_frame(self):
        """Update the display with the latest frame."""
        if self.engine is None or not self.engine.is_running():
            self._stop_pipeline()
            return
            
        # Get annotated frame
        frame = self.engine.get_annotated_frame()
        if frame is None:
            return
            
        state = self.engine.get_state()
        
        # Draw metrics overlay on frame
        cv2.putText(frame, f"FPS: {state['fps']:.1f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"CPU: {state['cpu']:.0f}%", (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"GPU: {state['gpu']:.0f}%", (10, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Total: {state['total_count']}", (10, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Convert to Qt format
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qt_img = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        
        # Scale to fit label (FastTransformation for speed)
        scaled = qt_img.scaled(
            self.video_label.size(),
            Qt.KeepAspectRatio,
            Qt.FastTransformation  # Was SmoothTransformation - faster but slightly lower quality
        )
        self.video_label.setPixmap(QPixmap.fromImage(scaled))
        
        # Update metrics
        self.fps_label.setText(f"{state['fps']:.1f}")
        self.cpu_bar.setValue(int(state['cpu']))
        self.gpu_bar.setValue(int(state['gpu']))
        self.frame_label.setText(f"{state['frame_id']} / {state['total_frames']}")
        self.video_progress.setValue(int(state['progress']))
        
        # Update counts
        self.total_label.setText(str(state['total_count']))
        for cls_name in CLASS_NAMES:
            count = state['counts'].get(cls_name, 0)
            if cls_name in self.count_labels:
                self.count_labels[cls_name].setText(str(count))
                
    def closeEvent(self, event):
        """Handle window close."""
        if self.engine and self.engine.is_running():
            self.engine.stop()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    
    # Dark theme
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(53, 53, 53))
    palette.setColor(QPalette.WindowText, Qt.white)
    palette.setColor(QPalette.Base, QColor(25, 25, 25))
    palette.setColor(QPalette.AlternateBase, QColor(53, 53, 53))
    palette.setColor(QPalette.ToolTipBase, Qt.white)
    palette.setColor(QPalette.ToolTipText, Qt.white)
    palette.setColor(QPalette.Text, Qt.white)
    palette.setColor(QPalette.Button, QColor(53, 53, 53))
    palette.setColor(QPalette.ButtonText, Qt.white)
    palette.setColor(QPalette.BrightText, Qt.red)
    palette.setColor(QPalette.Highlight, QColor(42, 130, 218))
    palette.setColor(QPalette.HighlightedText, Qt.black)
    app.setPalette(palette)
    
    window = TrafficMonitorGUI()
    window.show()
    
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
