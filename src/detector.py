import onnxruntime as ort
import numpy as np
import cv2
import logging
import os

from .config import DETECTOR_CONFIG, DEFAULT_MODEL_PATH

logger = logging.getLogger("Detector")


class YOLODetector:
    def __init__(
        self,
        model_path: str,
        conf_threshold: float = None,
        iou_thres=None,
        input_size=None,
        providers=None,
        warmup=True
    ):
        self.logger = logger
        
        # Config defaults if not specified
        self.conf_thres = conf_threshold if conf_threshold is not None else DETECTOR_CONFIG["conf_threshold"]
        self.iou_thres = iou_thres or DETECTOR_CONFIG["iou_threshold"]
        self.input_size = input_size or DETECTOR_CONFIG["input_size"]
        
        # Resolve model path
        if model_path is None:
            model_path = DEFAULT_MODEL_PATH
            
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")

        # Select providers (priority: TensorRT > CUDA > CPU)
        if providers is None:
            available = ort.get_available_providers()
            logger.info(f"Available providers: {available}")
            
            if "TensorrtExecutionProvider" in available:
                # TensorRT provides best performance on NVIDIA GPUs
                providers = [
                    ("TensorrtExecutionProvider", {
                        "device_id": 0,
                        "trt_max_workspace_size": 2147483648,  # 2GB
                        "trt_fp16_enable": True,  # Enable FP16 for faster inference
                    }),
                    ("CUDAExecutionProvider", {"device_id": 0}),
                    "CPUExecutionProvider"
                ]
                logger.info("TensorRT available - using GPU acceleration")
            elif "CUDAExecutionProvider" in available:
                providers = [
                    ("CUDAExecutionProvider", {
                        "device_id": 0,
                        "arena_extend_strategy": "kNextPowerOfTwo",
                        "cudnn_conv_algo_search": "DEFAULT",
                    }),
                    "CPUExecutionProvider"
                ]
                logger.info("CUDA available - using GPU acceleration")
            else:
                providers = ["CPUExecutionProvider"]
                logger.warning("No GPU available, using CPU")

        logger.info(f"Loading model: {model_path}")
        logger.info(f"Using providers: {providers}")

        # Tries GPU first, fall back to CPU
        session = None
        active_provider = None
        
        if 'CUDAExecutionProvider' in available:
            try:
                session = ort.InferenceSession(model_path, providers=providers)
                # Check which provider is actually being used
                active_provider = session.get_providers()[0]
                if active_provider == 'CUDAExecutionProvider':
                    self.logger.info("Successfully initialized CUDA GPU acceleration")
                else:
                    self.logger.warning("CUDA requested but fell back to CPU")
                    self._log_cuda_help()
            except Exception as e:
                self.logger.warning(f"Failed to initialize CUDA: {e}")
                self._log_cuda_help()
                session = None
        
        if session is None or active_provider == 'CPUExecutionProvider':
            self.logger.info("Using CPU execution provider")
            session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
            active_provider = 'CPUExecutionProvider'
        
        self.session = session
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

        # Log model info
        input_shape = self.session.get_inputs()[0].shape
        logger.info(f"Input shape: {input_shape}")
        logger.info(f"Output names: {self.output_names}")
        
        # Get actual provider being used
        actual_provider = self.session.get_providers()[0]
        logger.info(f"Active provider: {actual_provider}")
        
        # Warmup inference
        if warmup:
            self._warmup()

    def _warmup(self, n=3):
        """Run warmup inferences to initialize CUDA context."""
        logger.info(f"Running {n} warmup inferences...")
        dummy = np.zeros((1, 3, *self.input_size), dtype=np.float32)
        
        for i in range(n):
            try:
                self.session.run(self.output_names, {self.input_name: dummy})
            except Exception as e:
                logger.warning(f"Warmup {i+1} failed: {e}")
                
        logger.info("Warmup complete")

    def preprocess(self, frame):
        """Preprocess frame for YOLOv8.
        
        Note: Model expects BGR input (matching training data from OpenCV).
        """
        img = cv2.resize(frame, self.input_size)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
        img = np.expand_dims(img, axis=0)   # Add batch dim
        return img

    def infer(self, frame):
        """Run inference and return detections."""
        inp = self.preprocess(frame)
        
        try:
            outputs = self.session.run(self.output_names, {self.input_name: inp})
        except Exception as e:
            logger.error(f"Inference error: {e}")
            return []
            
        preds = outputs[0]
        return self.postprocess(preds, frame.shape[:2])

    def postprocess(self, preds, original_shape):
        """Process YOLOv8 output with correct NMS format.
        
        cv2.dnn.NMSBoxes expects [x, y, width, height] format.
        """
        preds = preds[0]  # Remove batch dim -> [15, 8400]

        # YOLOv8 outputs [C, N] where C=num_features, N=num_predictions
        # Transpose to [N, C] -> [8400, 15]
        preds = preds.T

        num_outputs = preds.shape[1]
        
        if num_outputs < 5:
            logger.warning(f"Unexpected output shape: {preds.shape}")
            return []

        # Extract boxes (cx, cy, w, h) and class scores
        boxes_cxcywh = preds[:, :4]
        
        if num_outputs == 5:
            # Single class
            confidences = preds[:, 4]
            class_ids = np.zeros(len(preds), dtype=np.int32)
        else:
            # Multi-class
            class_scores = preds[:, 4:]
            class_ids = np.argmax(class_scores, axis=1)
            confidences = np.max(class_scores, axis=1)

        # Filter by confidence first (speeds up NMS)
        mask = confidences > self.conf_thres
        boxes_cxcywh = boxes_cxcywh[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        if len(boxes_cxcywh) == 0:
            return []

        # Scale factors from model input to original frame
        h, w = original_shape
        scale_x = w / self.input_size[0]
        scale_y = h / self.input_size[1]

        # Convert center-xy to top-left-xy for NMS: [cx, cy, w, h] -> [x, y, w, h]
        # NMS expects [left, top, width, height]
        boxes_xywh = np.copy(boxes_cxcywh)
        boxes_xywh[:, 0] = (boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2) * scale_x  # left
        boxes_xywh[:, 1] = (boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2) * scale_y  # top
        boxes_xywh[:, 2] = boxes_cxcywh[:, 2] * scale_x  # width
        boxes_xywh[:, 3] = boxes_cxcywh[:, 3] * scale_y  # height

        # NMS with correct [x, y, w, h] format
        indices = cv2.dnn.NMSBoxes(
            boxes_xywh.tolist(),
            confidences.tolist(),
            self.conf_thres,
            self.iou_thres
        )

        results = []
        frame_area = h * w
        max_box_area = frame_area * 0.20  # Reject boxes > 20% of frame
        
        if len(indices) > 0:
            indices = indices.flatten()
            for i in indices:
                x, y, bw, bh = boxes_xywh[i]
                
                # Skip unreasonably large boxes (likely false positives)
                box_area = bw * bh
                if box_area > max_box_area:
                    continue
                
                # Convert to [x1, y1, x2, y2] for output
                x1 = int(max(0, x))
                y1 = int(max(0, y))
                x2 = int(min(w, x + bw))
                y2 = int(min(h, y + bh))
                
                results.append([
                    x1, y1, x2, y2,
                    float(confidences[i]),
                    int(class_ids[i])
                ])

        return results

    @staticmethod
    def xywh2xyxy(x):
        """Convert [x_center, y_center, w, h] to [x1, y1, x2, y2]."""
        y = np.zeros_like(x)
        y[:, 0] = x[:, 0] - x[:, 2] / 2
        y[:, 1] = x[:, 1] - x[:, 3] / 2
        y[:, 2] = x[:, 0] + x[:, 2] / 2
        y[:, 3] = x[:, 1] + x[:, 3] / 2
        return y

    def _log_cuda_help(self):
        """Log helpful information for fixing CUDA issues."""
        self.logger.warning("=" * 60)
        self.logger.warning("GPU acceleration unavailable. To enable CUDA:")
        self.logger.warning("1. Install CUDA Toolkit 12.x: https://developer.nvidia.com/cuda-downloads")
        self.logger.warning("2. Install cuDNN 9.x: https://developer.nvidia.com/cudnn")
        self.logger.warning("3. Add CUDA bin folder to system PATH")
        self.logger.warning("4. Restart your terminal/IDE")
        self.logger.warning("=" * 60)
