import cv2
import numpy as np
import os
import json
import time

# Set custom model directory inside the project to keep everything contained
os.environ['INSIGHTFACE_HOME'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.insightface')

from embedding_extractor import EmbeddingExtractor
from faiss_index import FAISSIndex
from tracker import Tracker

class FaceRecognizer:
    def __init__(self, database_dir='database', threshold=1.0, providers=['CUDAExecutionProvider', 'CPUExecutionProvider']):
        """
        Initializes the recognition pipeline.
        threshold (float): FAISS FlatL2 distance threshold (default 1.0, lower is stricter)
        """
        self.database_dir = database_dir
        self.threshold = threshold
        self.index_path = os.path.join(database_dir, 'faces.index')
        self.labels_path = os.path.join(database_dir, 'labels.json')

        # Load FAISS vector index
        self.faiss_index = FAISSIndex(dimension=512)
        if os.path.exists(self.index_path):
            self.faiss_index.load(self.index_path)
            print(f"[INFO] Loaded FAISS index with {self.faiss_index.total_count} vectors.")
        else:
            print("[WARNING] FAISS index file not found. System will flag everyone as 'Unknown'.")

        # Load names mapping
        self.labels = []
        if os.path.exists(self.labels_path):
            with open(self.labels_path, 'r') as f:
                self.labels = json.load(f)
            print(f"[INFO] Loaded {len(self.labels)} label mappings.")

        # Initialize ArcFace model (loads detection and recognition to share the same model instance)
        self.extractor = EmbeddingExtractor(providers=providers)
        self.detector = self.extractor.app  # Shared InsightFace instance
        self.tracker = Tracker(max_age=30, min_iou=0.30)

    @property
    def device_info(self):
        gpu_active = getattr(self.extractor, 'gpu_available', False)
        return 'GPU (CUDA)' if gpu_active else 'CPU'

    def reload_database(self):
        """
        Reloads the FAISS index and labels from disk to apply new user registrations.
        """
        if os.path.exists(self.index_path):
            self.faiss_index.load(self.index_path)
            print(f"[INFO] Reloaded FAISS index. Total vectors: {self.faiss_index.total_count}")
        if os.path.exists(self.labels_path):
            with open(self.labels_path, 'r') as f:
                self.labels = json.load(f)
            print(f"[INFO] Reloaded labels. Total labels: {len(self.labels)}")

    def process_frame(self, frame):
        """
        Processes a single video frame.
        1. Detects faces and extracts embeddings.
        2. Queries FAISS for identity.
        3. Feeds results to the tracker to stabilize identities.
        Returns:
            list: List of active Track objects in the frame.
        """
        # Run detection and embedding extraction in a single pass (optimized)
        faces = self.detector.get(frame)
        
        detections = []
        for face in faces:
            bbox = face.bbox.astype(int).tolist()  # [x1, y1, x2, y2]
            det_score = float(face.det_score)
            
            label = "Unknown"
            confidence = det_score
            
            # Query FAISS only if database contains records
            if self.faiss_index.total_count > 0:
                embedding = getattr(face, 'normed_embedding', None)
                if embedding is None:
                    embedding = face.embedding
                    if embedding is not None:
                        norm = np.linalg.norm(embedding)
                        if norm > 0:
                            embedding = embedding / norm

                if embedding is not None:
                    distances, indices = self.faiss_index.search(embedding, k=1)
                    dist = distances[0]
                    idx = indices[0]
                    
                    # Vector search matching logic
                    if idx != -1 and dist < self.threshold:
                        if idx < len(self.labels):
                            label = self.labels[idx]
                            # Map L2 distance to a percentage scale (L2 dist ranges 0 to 2 for normalized vectors)
                            # We map 0.0 -> 100% and 1.2 -> 0% (any distance > 1.2 is considered 0%)
                            confidence = max(0.0, 1.0 - (dist / 1.2))

            detections.append({
                'bbox': bbox,
                'label': label,
                'confidence': confidence
            })
            
        # Update tracks with new detections
        active_tracks = self.tracker.update(detections)
        return active_tracks

if __name__ == '__main__':
    print("--- Phase 8: Testing Real-Time Face Recognition ---")
    recognizer = FaceRecognizer()
    
    # Try opening webcam (0)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[WARNING] Could not open webcam. Utilizing synthetic frame test.")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(frame, "Webcam Off (Test Image)", (150, 240), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    else:
        print("[INFO] Webcam active.")
        ret, frame = cap.read()
        
    start_time = time.time()
    tracks = recognizer.process_frame(frame)
    fps = 1.0 / (time.time() - start_time)
    print(f"[INFO] Processed frame at {fps:.2f} FPS. Found {len(tracks)} tracked person(s).")
    
    for track in tracks:
        x1, y1, x2, y2 = track.bbox
        print(f"Track {track.track_id}: Name={track.label}, Box=[{x1}, {y1}, {x2}, {y2}]")
        
        # Draw bounding boxes and text overlays
        color = (0, 255, 0) if track.label != "Unknown" else (0, 0, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"ID {track.track_id}: {track.label}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Save validation image
    out_path = "recognition_test.jpg"
    cv2.imwrite(out_path, frame)
    print(f"[SUCCESS] Saved test recognition frame to: {os.path.abspath(out_path)}")
    
    if cap.isOpened():
        cap.release()
    cv2.destroyAllWindows()
