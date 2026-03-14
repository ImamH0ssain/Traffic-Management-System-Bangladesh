import cv2
import time
import threading
import queue
import numpy as np
import psutil
import logging
import os
from collections import Counter

try:
    import GPUtil
except ImportError:
    GPUtil = None

from .config import (
    CLASS_NAMES, get_color, get_class_name,
    PIPELINE_CONFIG, DEFAULT_OUTPUT_PATH, OUTPUT_DIR
)

# ============================================================
# LOGGING SETUP
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger("Pipeline")

# ============================================================
# FPS COUNTER
# ============================================================

class FPSCounter:
    def __init__(self, window=30):
        self.times = []
        self.window = window

    def update(self):
        now = time.time()
        self.times.append(now)
        if len(self.times) > self.window:
            self.times.pop(0)

    def fps(self):
        if len(self.times) < 2:
            return 0.0
        return (len(self.times) - 1) / (self.times[-1] - self.times[0])


# ============================================================
# PIPELINE ENGINE (Thread-safe, GUI-independent)
# ============================================================

class PipelineEngine:
    """
    Manages the concurrent pipeline with queues and threads.
    Can be controlled by external GUI via start/stop/pause.
    """
    
    def __init__(self, detector, tracker, input_size=(640, 640), preserve_aspect=None):
        self.detector = detector
        self.tracker = tracker
        self.input_size = input_size
        self.preserve_aspect = preserve_aspect if preserve_aspect is not None else PIPELINE_CONFIG["preserve_aspect_ratio"]
        
        # Queues
        self.capture_queue = queue.Queue(maxsize=PIPELINE_CONFIG["capture_queue_size"])
        self.detection_queue = queue.Queue(maxsize=PIPELINE_CONFIG["detection_queue_size"])
        
        # Control events
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        
        # Shared state for GUI (with RLock for nested access)
        self.shared_state = {
            "frame": None,
            "original_size": (640, 640),
            "tracks": [],
            "detections": [],
            "fps": 0.0,
            "detection_fps": 0.0,
            "cpu": 0.0,
            "gpu": 0.0,
            "counts": {},
            "total_count": 0,
            "frame_id": 0,
            "total_frames": 0,
            "video_fps": 30.0,
            "progress": 0.0
        }
        self.state_lock = threading.RLock()
        
        # Video capture
        self.video_path = None
        self.video_writer = None
        self.output_path = None
        self.source_fps = 30.0
        
        # Threads
        self.threads = []
        self.fps_counter = FPSCounter()           # Tracker/output FPS
        self.detection_fps_counter = FPSCounter()  # Detection stage FPS
        
    def start(self, video_path, output_path=None):
        """Start the pipeline."""
        if not os.path.exists(video_path):
            logger.error(f"Video file not found: {video_path}")
            raise FileNotFoundError(f"Video file not found: {video_path}")
            
        self.video_path = video_path
        
        # Generate unique output filename with timestamp
        if output_path is None:
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            input_name = os.path.splitext(os.path.basename(video_path))[0]
            self.output_path = os.path.join(OUTPUT_DIR, f"{input_name}_{timestamp}.mp4")
        else:
            self.output_path = output_path
        
        # Ensure output directory exists
        os.makedirs(os.path.dirname(self.output_path) or OUTPUT_DIR, exist_ok=True)
        
        # Reset events
        self.stop_event.clear()
        self.pause_event.clear()
        
        # Clear queues
        self._clear_queues()
        
        # Reset tracker
        self.tracker.reset()
        
        # Reset FPS counters
        self.fps_counter = FPSCounter()
        self.detection_fps_counter = FPSCounter()
        
        # Start threads
        self.threads = [
            threading.Thread(target=self._capture_thread, name="Capture", daemon=True),
            threading.Thread(target=self._detector_thread, name="Detector", daemon=True),
            threading.Thread(target=self._tracker_thread, name="Tracker", daemon=True),
        ]
        
        for t in self.threads:
            t.start()
            
        logger.info(f"Pipeline started - Input: {video_path}")
        
    def stop(self):
        """Stop the pipeline."""
        self.stop_event.set()
        self.pause_event.clear()
        
        # Wait for threads
        for t in self.threads:
            t.join(timeout=2.0)
            
        # Release video writer
        if self.video_writer:
            self.video_writer.release()
            self.video_writer = None
            logger.info(f"Output saved: {self.output_path}")
            
        self._clear_queues()
        logger.info("Pipeline stopped")
        
    def pause(self):
        """Pause the pipeline."""
        self.pause_event.set()
        logger.info("Pipeline paused")
        
    def resume(self):
        """Resume the pipeline."""
        self.pause_event.clear()
        logger.info("Pipeline resumed")
        
    def is_running(self):
        return not self.stop_event.is_set()
        
    def is_paused(self):
        return self.pause_event.is_set()
        
    def get_state(self):
        """Get current state (thread-safe)."""
        with self.state_lock:
            return dict(self.shared_state)
            
    def get_annotated_frame(self):
        """Get frame with annotations drawn."""
        with self.state_lock:
            if self.shared_state["frame"] is None:
                return None
                
            frame = self.shared_state["frame"].copy()
            tracks = list(self.shared_state["tracks"])
            
        # Draw bounding boxes with confidence
        for t in tracks:
            if len(t) >= 7:
                x1, y1, x2, y2, track_id, cls_id, score = t[:7]
            elif len(t) >= 6:
                x1, y1, x2, y2, track_id, cls_id = t[:6]
                score = 0.0
            else:
                x1, y1, x2, y2, track_id = t[:5]
                cls_id, score = 0, 0.0

            cls_id = max(0, min(int(cls_id), len(CLASS_NAMES) - 1))
            color = get_color(cls_id)
            
            # Label with confidence score
            label = f"{CLASS_NAMES[cls_id]} ID:{track_id} {score:.2f}"

            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            
            # Background for text
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (int(x1), int(y1) - th - 8), (int(x1) + tw, int(y1)), color, -1)
            cv2.putText(
                frame, label, (int(x1), int(y1) - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
            )

        return frame
        
    def write_frame(self, frame):
        """Write frame to video output."""
        if frame is None:
            return
            
        if self.video_writer is None:
            h, w = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            # Use source video FPS for proper playback speed
            self.video_writer = cv2.VideoWriter(
                self.output_path, fourcc, self.source_fps, (w, h)
            )
            logger.info(f"Video writer initialized: {w}x{h} @ {self.source_fps:.1f}fps")
            
        self.video_writer.write(frame)
        
    def _clear_queues(self):
        for q in [self.capture_queue, self.detection_queue]:
            while not q.empty():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
    
    def _resize_with_aspect(self, frame, target_size):
        """Resize frame preserving aspect ratio with letterboxing."""
        h, w = frame.shape[:2]
        target_w, target_h = target_size
        
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        resized = cv2.resize(frame, (new_w, new_h))
        
        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        
        x_offset = (target_w - new_w) // 2
        y_offset = (target_h - new_h) // 2
        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
        
        return canvas, scale, x_offset, y_offset                    
                    
    def _capture_thread(self):
        cap = cv2.VideoCapture(self.video_path)
        
        if not cap.isOpened():
            logger.error(f"Failed to open video: {self.video_path}")
            self.stop_event.set()
            return
        
        # Get video properties
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # Store source FPS for video writer
        self.source_fps = fps if fps > 0 else 30.0
        
        logger.info(f"Video: {orig_w}x{orig_h} @ {fps:.1f}fps, {total_frames} frames")
        
        with self.state_lock:
            self.shared_state["original_size"] = (orig_w, orig_h)
            self.shared_state["total_frames"] = total_frames
            self.shared_state["video_fps"] = self.source_fps
            
        frame_id = 0
        
        while not self.stop_event.is_set():
            # Handle pause
            while self.pause_event.is_set() and not self.stop_event.is_set():
                time.sleep(0.05)
                
            ret, frame = cap.read()
            if not ret:
                logger.info("End of video reached")
                break
            
            # Resize with or without aspect preservation
            if self.preserve_aspect:
                processed, scale, x_off, y_off = self._resize_with_aspect(frame, self.input_size)
            else:
                processed = cv2.resize(frame, self.input_size)
                scale, x_off, y_off = 1.0, 0, 0
                
            packet = {
                "frame": processed,
                "original_frame": frame,
                "ts": time.time(),
                "frame_id": frame_id,
                "scale": scale,
                "offset": (x_off, y_off)
            }
            frame_id += 1
            
            # Drop old frames if full
            if self.capture_queue.full():
                try:
                    self.capture_queue.get_nowait()
                except queue.Empty:
                    pass
                    
            self.capture_queue.put(packet)
            
        cap.release()
        self.stop_event.set()
        
    def _detector_thread(self):
        while not self.stop_event.is_set():
            # Handle pause
            while self.pause_event.is_set() and not self.stop_event.is_set():
                time.sleep(0.05)
                
            try:
                packet = self.capture_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            
            try:
                detections = self.detector.infer(packet["frame"])
                # NOTE: Coordinates stay in letterboxed space since we display on letterboxed frame
            except Exception as e:
                logger.error(f"Detection error: {e}")
                detections = []
            
            out = {
                "frame": packet["frame"],
                "detections": detections,
                "ts": packet["ts"],
                "frame_id": packet["frame_id"]
            }
            
            if self.detection_queue.full():
                try:
                    self.detection_queue.get_nowait()
                except queue.Empty:
                    pass
                    
            self.detection_queue.put(out)
            self.detection_fps_counter.update()  # Track detection throughput
            
    def _tracker_thread(self):
        while not self.stop_event.is_set():
            # Handle pause
            while self.pause_event.is_set() and not self.stop_event.is_set():
                time.sleep(0.05)
                
            try:
                packet = self.detection_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            
            try:
                tracks = self.tracker.update(packet["detections"])
            except Exception as e:
                logger.error(f"Tracking error: {e}")
                tracks = []
            
            # Update FPS
            self.fps_counter.update()
            fps = self.fps_counter.fps()
            
            # System metrics - CPU is non-blocking
            cpu = psutil.cpu_percent(interval=None)
            
            # GPU metrics only every 30 frames (GPUtil.getGPUs() is slow!)
            gpu = self.shared_state.get("gpu", 0)
            if GPUtil and packet["frame_id"] % 30 == 0:
                try:
                    gpus = GPUtil.getGPUs()
                    if gpus:
                        gpu = gpus[0].load * 100
                except:
                    pass
                    
            # Object counts (per-class and total)
            counts = Counter([t[5] if len(t) >= 6 else 0 for t in tracks])
            counts_dict = {CLASS_NAMES[min(int(k), len(CLASS_NAMES)-1)]: v for k, v in counts.items()}
            total_count = sum(counts.values())
            
            # Calculate progress
            total_frames = self.shared_state.get("total_frames", 1)
            progress = (packet["frame_id"] / max(total_frames, 1)) * 100
            
            # Update shared state
            with self.state_lock:
                self.shared_state["frame"] = packet["frame"]
                self.shared_state["tracks"] = tracks
                self.shared_state["detections"] = packet["detections"]
                self.shared_state["fps"] = fps
                self.shared_state["detection_fps"] = self.detection_fps_counter.fps()
                self.shared_state["cpu"] = cpu
                self.shared_state["gpu"] = gpu
                self.shared_state["counts"] = counts_dict
                self.shared_state["total_count"] = total_count
                self.shared_state["frame_id"] = packet["frame_id"]
                self.shared_state["progress"] = progress
            
            # Write annotated frame to output video
            annotated = self.get_annotated_frame()
            if annotated is not None:
                self.write_frame(annotated)


# ============================================================
# LEGACY LAUNCHER (for backwards compatibility)
# ============================================================

def run_pipeline(video_path, detector, tracker, output_path=None):
    """Legacy launcher using cv2.imshow."""
    engine = PipelineEngine(detector, tracker)
    
    try:
        engine.start(video_path, output_path)
    except FileNotFoundError as e:
        logger.error(str(e))
        return
    
    try:
        while engine.is_running():
            frame = engine.get_annotated_frame()
            if frame is not None:
                state = engine.get_state()
                
                # Draw overlay
                cv2.putText(frame, f"FPS: {state['fps']:.1f}", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(frame, f"CPU: {state['cpu']:.0f}%", (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(frame, f"GPU: {state['gpu']:.0f}%", (10, 75),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Progress and total
                cv2.putText(frame, f"Frame: {state['frame_id']}/{state['total_frames']}", (10, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                cv2.putText(frame, f"Total: {state['total_count']}", (10, 125),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                
                # Object counts per class
                y = 150
                for cls_name, count in state["counts"].items():
                    cv2.putText(frame, f"{cls_name}: {count}", (10, y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    y += 20
                    
                engine.write_frame(frame)
                cv2.imshow("Traffic Monitor", frame)
                
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
                
            time.sleep(0.001)
            
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    finally:
        engine.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    from .detector import YOLODetector
    from .tracker import ByteTrackerWrapper

    detector = YOLODetector()
    tracker = ByteTrackerWrapper()

    run_pipeline("data/video.mp4", detector, tracker)
