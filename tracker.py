import time
from collections import Counter

def calculate_iou(boxA, boxB):
    """
    Calculates the Intersection over Union (IoU) of two bounding boxes.
    Bounding boxes are represented as [x1, y1, x2, y2].
    """
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0:
        return 0.0

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    unionArea = float(boxAArea + boxBArea - interArea)
    if unionArea == 0:
        return 0.0

    return interArea / unionArea

class Track:
    def __init__(self, track_id, bbox, initial_label="Unknown"):
        self.track_id = track_id
        self.bbox = bbox  # [x1, y1, x2, y2]
        self.history = [bbox]
        self.first_seen = time.time()
        self.last_seen = time.time()
        self.missing_count = 0
        self.velocity = [0.0, 0.0, 0.0, 0.0]  # Bounding box velocity vector [vx1, vy1, vx2, vy2] in pixels/sec
        
        # Identity stability and voting
        self.label_votes = []  # Tracks labels identified across frames
        self.label = initial_label
        self.stable_identity = False  # Mark True when label is consistent
        self.consecutive_matches = 0
        self.recognition_skip_counter = 0  # Frame count to skip embedding extraction

    def update(self, bbox, label=None):
        """
        Updates the track with a new bounding box and optional face label.
        """
        current_time = time.time()
        dt = current_time - self.last_seen
        
        # Smooth bounding box coordinates using Exponential Moving Average (EMA) to eliminate jitter
        alpha = 0.45  # Weight of the new detection (lower = smoother, higher = more responsive)
        prev_bbox = self.bbox
        
        # Calculate velocity vector (displacement per second)
        if dt > 0 and prev_bbox is not None:
            self.velocity = [
                (bbox[0] - prev_bbox[0]) / dt,
                (bbox[1] - prev_bbox[1]) / dt,
                (bbox[2] - prev_bbox[2]) / dt,
                (bbox[3] - prev_bbox[3]) / dt
            ]
        else:
            self.velocity = [0.0, 0.0, 0.0, 0.0]

        self.last_seen = current_time
        
        self.bbox = [
            int(alpha * bbox[0] + (1 - alpha) * prev_bbox[0]),
            int(alpha * bbox[1] + (1 - alpha) * prev_bbox[1]),
            int(alpha * bbox[2] + (1 - alpha) * prev_bbox[2]),
            int(alpha * bbox[3] + (1 - alpha) * prev_bbox[3])
        ]
        
        self.history.append(self.bbox)
        if len(self.history) > 30:
            self.history.pop(0)
            
        self.missing_count = 0
        
        if label:
            self.label_votes.append(label)
            if len(self.label_votes) > 15:
                self.label_votes.pop(0)
                
            # Perform majority voting for identity stabilization
            vote_counts = Counter(self.label_votes)
            majority_label, count = vote_counts.most_common(1)[0]
            
            # If the majority label has >= 60% of the recent votes, set it as stable
            if count >= 3 and (count / len(self.label_votes)) >= 0.60:
                self.label = majority_label
                if majority_label != "Unknown":
                    self.stable_identity = True
            else:
                # If we have a stable identity, keep it to prevent flickering to Unknown on noise
                if not self.stable_identity:
                    self.label = majority_label
        
        # Manage skipping recognition to increase FPS
        if self.stable_identity:
            self.consecutive_matches += 1
        else:
            self.consecutive_matches = 0

    def increment_missing(self):
        """
        Increments the frame count of how long the track has been missing.
        """
        self.missing_count += 1
        
    @property
    def should_skip_recognition(self):
        """
        Determines whether embedding extraction and FAISS lookup can be skipped.
        If identity is stable, we skip recognition for 10 frames to optimize CPU load.
        """
        if self.stable_identity and self.consecutive_matches > 5:
            if self.recognition_skip_counter > 0:
                self.recognition_skip_counter -= 1
                return True
            else:
                # Reset counter to skip next 10 frames after checking again
                self.recognition_skip_counter = 10
                return False
        return False

class Tracker:
    def __init__(self, max_age=30, min_iou=0.30):
        self.max_age = max_age
        self.min_iou = min_iou
        self.next_track_id = 1
        self.tracks = {}  # track_id -> Track

    def update(self, detections):
        """
        Updates the tracker with detections from the current frame.
        Args:
            detections (list): List of dicts, e.g., [{'bbox': [x1, y1, x2, y2], 'label': 'Unknown'}]
        Returns:
            list: List of currently active Track objects.
        """
        # 1. Mark all existing tracks as missing
        for track in self.tracks.values():
            track.increment_missing()

        # 2. Match detections with existing active tracks based on IoU
        matched_tracks = {}
        matched_detections = set()

        active_tracks = [t for t in self.tracks.values() if t.missing_count <= 1]

        if len(active_tracks) > 0 and len(detections) > 0:
            associations = []
            for track in active_tracks:
                for det_idx, det in enumerate(detections):
                    iou = calculate_iou(track.bbox, det['bbox'])
                    if iou >= self.min_iou:
                        associations.append((iou, track.track_id, det_idx))
            
            # Sort associations by IoU in descending order
            associations.sort(key=lambda x: x[0], reverse=True)
            
            used_tracks = set()
            for iou, track_id, det_idx in associations:
                if track_id not in used_tracks and det_idx not in matched_detections:
                    used_tracks.add(track_id)
                    matched_detections.add(det_idx)
                    
                    det = detections[det_idx]
                    track = self.tracks[track_id]
                    # Update track with new box and label
                    track.update(det['bbox'], det.get('label'))
                    matched_tracks[track_id] = track

        # 3. Create new tracks for unmatched detections
        for det_idx, det in enumerate(detections):
            if det_idx not in matched_detections:
                new_id = self.next_track_id
                self.next_track_id += 1
                new_track = Track(new_id, det['bbox'], det.get('label', 'Unknown'))
                if det.get('label'):
                    new_track.label_votes.append(det['label'])
                self.tracks[new_id] = new_track

        # 4. Delete old tracks that exceeded max missing age
        inactive_ids = [tid for tid, t in self.tracks.items() if t.missing_count > self.max_age]
        for tid in inactive_ids:
            del self.tracks[tid]

        # Return tracks present in the current frame
        return [t for t in self.tracks.values() if t.missing_count == 0]
