import numpy as np
from enum import Enum, auto
import logging

logger = logging.getLogger("Tracker")


# ============================================================
# KALMAN FILTER FOR BOUNDING BOX TRACKING
# ============================================================

class KalmanBoxTracker:
    """
    Kalman Filter for tracking bounding boxes.
    State: [x_center, y_center, area, aspect_ratio, vx, vy, va]
    Measurement: [x_center, y_center, area, aspect_ratio]
    """
    
    def __init__(self, bbox):
        # State dimension: 7 (x, y, area, ratio, vx, vy, va)
        # Measurement dimension: 4 (x, y, area, ratio)
        
        self.dim_x = 7
        self.dim_z = 4
        
        # State transition matrix (constant velocity model)
        self.F = np.eye(self.dim_x, dtype=np.float64)
        self.F[0, 4] = 1  # x += vx
        self.F[1, 5] = 1  # y += vy
        self.F[2, 6] = 1  # area += va
        
        # Measurement matrix
        self.H = np.zeros((self.dim_z, self.dim_x), dtype=np.float64)
        self.H[0, 0] = 1  # x
        self.H[1, 1] = 1  # y
        self.H[2, 2] = 1  # area
        self.H[3, 3] = 1  # ratio
        
        # Process noise covariance (lower = smoother predictions)
        self.Q = np.eye(self.dim_x, dtype=np.float64)
        self.Q[:4, :4] *= 0.1     # Low noise for position/size
        self.Q[4:, 4:] *= 0.001   # Very low noise for velocities
        
        # Measurement noise covariance (lower = trust detections more)
        self.R = np.eye(self.dim_z, dtype=np.float64) * 1.0
        
        # State covariance
        self.P = np.eye(self.dim_x, dtype=np.float64) * 10
        self.P[4:, 4:] *= 100  # Moderate uncertainty for initial velocities
        
        # Initialize state from bbox
        self.x = np.zeros((self.dim_x, 1), dtype=np.float64)
        self.x[:4] = self._bbox_to_z(bbox).reshape(-1, 1)
        
    def _bbox_to_z(self, bbox):
        """Convert [x1, y1, x2, y2] to [x_center, y_center, area, aspect_ratio]."""
        x1, y1, x2, y2 = bbox
        w = max(x2 - x1, 1)
        h = max(y2 - y1, 1)
        x_center = x1 + w / 2
        y_center = y1 + h / 2
        area = w * h
        ratio = w / h
        return np.array([x_center, y_center, area, ratio], dtype=np.float64)
    
    def _z_to_bbox(self, z):
        """Convert [x_center, y_center, area, aspect_ratio] to [x1, y1, x2, y2]."""
        x_center, y_center, area, ratio = z.flatten()
        area = max(area, 1)
        ratio = max(ratio, 0.1)
        w = np.sqrt(area * ratio)
        h = area / max(w, 1)
        x1 = x_center - w / 2
        y1 = y_center - h / 2
        x2 = x_center + w / 2
        y2 = y_center + h / 2
        return np.array([x1, y1, x2, y2], dtype=np.float64)
    
    def predict(self):
        """Predict next state and return predicted bbox."""
        # State prediction
        self.x = self.F @ self.x
        
        # Covariance prediction
        self.P = self.F @ self.P @ self.F.T + self.Q
        
        # Ensure area and ratio are positive
        self.x[2] = max(self.x[2, 0], 1)
        self.x[3] = max(self.x[3, 0], 0.1)
            
        return self._z_to_bbox(self.x[:4])
    
    def update(self, bbox):
        """Update state with new measurement."""
        z = self._bbox_to_z(bbox).reshape(-1, 1)
        
        # Innovation
        y = z - self.H @ self.x
        
        # Innovation covariance
        S = self.H @ self.P @ self.H.T + self.R
        
        # Kalman gain using solve (more numerically stable than inv)
        try:
            K = np.linalg.solve(S.T, (self.P @ self.H.T).T).T
        except np.linalg.LinAlgError:
            # Fallback to pseudo-inverse if singular
            K = self.P @ self.H.T @ np.linalg.pinv(S)
        
        # State update
        self.x = self.x + K @ y
        
        # Covariance update (Joseph form for numerical stability)
        I_KH = np.eye(self.dim_x) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        
        # Ensure area and ratio are positive
        self.x[2] = max(self.x[2, 0], 1)
        self.x[3] = max(self.x[3, 0], 0.1)
        
        return self._z_to_bbox(self.x[:4])
    
    def get_state(self):
        """Get current bbox state."""
        return self._z_to_bbox(self.x[:4])


# ============================================================
# TRACK STATES
# ============================================================

class TrackState(Enum):
    TENTATIVE = auto()
    CONFIRMED = auto()
    LOST = auto()


# ============================================================
# SINGLE TRACK OBJECT
# ============================================================

class Track:
    """Single object track with Kalman filter and state management."""
    _id_counter = 0
    
    def __init__(self, bbox, score, cls_id, n_init=3, max_age=30):
        Track._id_counter += 1
        self.track_id = Track._id_counter
        
        self.kf = KalmanBoxTracker(bbox)
        
        self.score = score
        self.cls_id = cls_id
        
        self.state = TrackState.TENTATIVE
        self.hits = 1
        self.age = 0
        self.time_since_update = 0
        
        self.n_init = n_init
        self.max_age = max_age
        
    def predict(self):
        """Predict next position using Kalman filter."""
        self.age += 1
        self.time_since_update += 1
        return self.kf.predict()
    
    def update(self, bbox, score, cls_id):
        """Update track with matched detection."""
        self.kf.update(bbox)
        self.score = score
        self.cls_id = cls_id
        self.hits += 1
        self.time_since_update = 0
        
        if self.state == TrackState.TENTATIVE and self.hits >= self.n_init:
            self.state = TrackState.CONFIRMED
            
        if self.state == TrackState.LOST:
            self.state = TrackState.CONFIRMED
            
    def mark_missed(self):
        """Mark track as missed (no detection this frame)."""
        if self.state == TrackState.CONFIRMED:
            if self.time_since_update > self.max_age:
                self.state = TrackState.LOST
                
    def is_confirmed(self):
        return self.state == TrackState.CONFIRMED
    
    def is_tentative(self):
        return self.state == TrackState.TENTATIVE
    
    def is_deleted(self):
        """Check if track should be deleted."""
        if self.state == TrackState.TENTATIVE and self.time_since_update > 2:
            return True
        if self.state == TrackState.LOST:
            return True
        if self.time_since_update > self.max_age:
            return True
        return False
    
    def get_bbox(self):
        """Get current (possibly predicted) bbox."""
        return self.kf.get_state()
    
    @classmethod
    def reset_id_counter(cls):
        cls._id_counter = 0


# ============================================================
# BYTETRACK TRACKER (FULL IMPLEMENTATION)
# ============================================================

class ByteTrackerWrapper:
    """
    Full ByteTrack implementation with:
    - Kalman filter prediction
    - Two-stage matching (high → low confidence)
    - Track state management (Tentative/Confirmed/Lost)
    """
    
    def __init__(
        self,
        fps=30,
        track_thresh=0.5,
        match_thresh=0.8,
        low_thresh=0.1,
        max_age=30,
        n_init=3
    ):
        self.track_thresh = track_thresh
        self.match_thresh = match_thresh
        self.low_thresh = low_thresh
        self.max_age = max_age
        self.n_init = n_init
        
        self.tracks = []
        self.frame_id = 0
        
        logger.info(f"ByteTrack initialized: thresh={track_thresh}, max_age={max_age}")
        
    def reset(self):
        """Reset tracker state."""
        self.tracks = []
        self.frame_id = 0
        Track.reset_id_counter()
        logger.info("Tracker reset")
        
    def update(self, detections):
        """
        Update tracks with new detections.
        
        Args:
            detections: List of [x1, y1, x2, y2, score, cls_id]
            
        Returns:
            List of [x1, y1, x2, y2, track_id, cls_id, score]
        """
        self.frame_id += 1
        
        # Step 1: Predict new locations for all tracks
        for track in self.tracks:
            track.predict()
            
        # Step 2: Split detections by confidence
        if len(detections) == 0:
            high_dets = np.empty((0, 6))
            low_dets = np.empty((0, 6))
        else:
            det_array = np.array(detections, dtype=np.float64)
            high_mask = det_array[:, 4] >= self.track_thresh
            low_mask = (det_array[:, 4] >= self.low_thresh) & (~high_mask)
            high_dets = det_array[high_mask]
            low_dets = det_array[low_mask]
            
        # Step 3: First association - HIGH confidence to confirmed tracks
        confirmed_tracks = [t for t in self.tracks if t.is_confirmed()]
        
        matched_t1, matched_d1, unmatched_tracks_1, unmatched_dets_high = \
            self._associate(confirmed_tracks, high_dets, self.match_thresh)
            
        for t_idx, d_idx in zip(matched_t1, matched_d1):
            confirmed_tracks[t_idx].update(
                high_dets[d_idx, :4],
                float(high_dets[d_idx, 4]),
                int(high_dets[d_idx, 5])
            )
            
        # Step 4: Second association - LOW confidence to remaining tracks
        remaining_tracks = [confirmed_tracks[i] for i in unmatched_tracks_1]
        
        if len(remaining_tracks) > 0 and len(low_dets) > 0:
            matched_t2, matched_d2, unmatched_tracks_2, _ = \
                self._associate(remaining_tracks, low_dets, self.match_thresh)
                
            for t_idx, d_idx in zip(matched_t2, matched_d2):
                remaining_tracks[t_idx].update(
                    low_dets[d_idx, :4],
                    float(low_dets[d_idx, 4]),
                    int(low_dets[d_idx, 5])
                )
                
            final_unmatched = [remaining_tracks[i] for i in unmatched_tracks_2]
        else:
            final_unmatched = remaining_tracks
            
        for track in final_unmatched:
            track.mark_missed()
            
        # Step 5: Associate unmatched high detections with tentative tracks
        tentative_tracks = [t for t in self.tracks if t.is_tentative()]
        unmatched_high_dets = high_dets[list(unmatched_dets_high)] if len(unmatched_dets_high) > 0 else np.empty((0, 6))
        
        if len(tentative_tracks) > 0 and len(unmatched_high_dets) > 0:
            matched_t3, matched_d3, unmatched_tent, unmatched_dets_final = \
                self._associate(tentative_tracks, unmatched_high_dets, self.match_thresh)
                
            for t_idx, d_idx in zip(matched_t3, matched_d3):
                tentative_tracks[t_idx].update(
                    unmatched_high_dets[d_idx, :4],
                    float(unmatched_high_dets[d_idx, 4]),
                    int(unmatched_high_dets[d_idx, 5])
                )
                
            for i in unmatched_tent:
                tentative_tracks[i].mark_missed()
                
            unmatched_dets_final = set(unmatched_dets_final)
        else:
            for track in tentative_tracks:
                track.mark_missed()
            unmatched_dets_final = set(range(len(unmatched_high_dets)))
            
        # Step 6: Create new tracks for unmatched high-confidence detections
        for i in unmatched_dets_final:
            det = unmatched_high_dets[i]
            new_track = Track(
                det[:4],
                float(det[4]),
                int(det[5]),
                n_init=self.n_init,
                max_age=self.max_age
            )
            self.tracks.append(new_track)
            
        # Step 7: Remove deleted tracks
        self.tracks = [t for t in self.tracks if not t.is_deleted()]
        
        # Step 8: Build output (confirmed tracks only)
        outputs = []
        for track in self.tracks:
            if track.is_confirmed() and track.time_since_update <= 1:
                bbox = track.get_bbox()
                x1, y1, x2, y2 = bbox
                
                # Clamp to valid frame bounds (0-640)
                x1 = max(0, min(640, int(x1)))
                y1 = max(0, min(640, int(y1)))
                x2 = max(0, min(640, int(x2)))
                y2 = max(0, min(640, int(y2)))
                
                # Skip invalid boxes (zero or negative size)
                if x2 <= x1 or y2 <= y1:
                    continue
                
                # Skip unreasonably large boxes (>20% of frame)
                box_area = (x2 - x1) * (y2 - y1)
                if box_area > 640 * 640 * 0.20:
                    continue
                
                outputs.append([
                    x1, y1, x2, y2,
                    track.track_id,
                    track.cls_id,
                    track.score
                ])
                
        return outputs
    
    def _associate(self, tracks, detections, thresh):
        """Associate tracks with detections using IoU."""
        if len(tracks) == 0 or len(detections) == 0:
            return [], [], list(range(len(tracks))), set(range(len(detections)))
            
        track_boxes = np.array([t.get_bbox() for t in tracks])
        det_boxes = detections[:, :4]
        
        iou_matrix = self._compute_iou_matrix(track_boxes, det_boxes)
        
        matched_tracks = []
        matched_dets = []
        matched_t_indices = set()
        matched_d_indices = set()
        
        # Sort by IoU descending (greedy matching)
        flat_indices = np.argsort(iou_matrix.ravel())[::-1]
        
        for flat_idx in flat_indices:
            t_idx, d_idx = np.unravel_index(flat_idx, iou_matrix.shape)
            
            if iou_matrix[t_idx, d_idx] < thresh:
                break
                
            if t_idx in matched_t_indices or d_idx in matched_d_indices:
                continue
                
            matched_tracks.append(t_idx)
            matched_dets.append(d_idx)
            matched_t_indices.add(t_idx)
            matched_d_indices.add(d_idx)
            
        unmatched_tracks = [i for i in range(len(tracks)) if i not in matched_t_indices]
        unmatched_dets = set(i for i in range(len(detections)) if i not in matched_d_indices)
        
        return matched_tracks, matched_dets, unmatched_tracks, unmatched_dets
    
    def _compute_iou_matrix(self, boxes1, boxes2):
        """Compute IoU matrix between two sets of boxes (vectorized)."""
        n1, n2 = len(boxes1), len(boxes2)
        
        # Expand dimensions for broadcasting
        boxes1 = boxes1[:, np.newaxis, :]  # (n1, 1, 4)
        boxes2 = boxes2[np.newaxis, :, :]  # (1, n2, 4)
        
        # Intersection
        x1 = np.maximum(boxes1[..., 0], boxes2[..., 0])
        y1 = np.maximum(boxes1[..., 1], boxes2[..., 1])
        x2 = np.minimum(boxes1[..., 2], boxes2[..., 2])
        y2 = np.minimum(boxes1[..., 3], boxes2[..., 3])
        
        inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        
        # Areas
        area1 = (boxes1[..., 2] - boxes1[..., 0]) * (boxes1[..., 3] - boxes1[..., 1])
        area2 = (boxes2[..., 2] - boxes2[..., 0]) * (boxes2[..., 3] - boxes2[..., 1])
        
        union = area1 + area2 - inter
        
        return np.where(union > 0, inter / union, 0)
