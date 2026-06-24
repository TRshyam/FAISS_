import cv2
import numpy as np
import sys
import os

# Set custom model directory inside the project to keep everything contained
os.environ['INSIGHTFACE_HOME'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.insightface')

from insightface.app import FaceAnalysis

class FaceDetector:
    def __init__(self, model_name='buffalo_l', det_size=(640, 640), providers=['CUDAExecutionProvider', 'CPUExecutionProvider']):
        """
        Initializes the InsightFace FaceAnalysis detector module.
        """
        print(f"Loading face detection model: {model_name}...")
        # allowed_modules=['detection'] limits the loaded models to face detection only, saving RAM.
        self.app = FaceAnalysis(name=model_name, allowed_modules=['detection'], providers=providers)
        
        # Check if CUDA is actually available in ONNX Runtime to bind correctly
        gpu_available = False
        if providers and 'CUDAExecutionProvider' in providers:
            import onnxruntime as ort
            if 'CUDAExecutionProvider' in ort.get_available_providers():
                gpu_available = True
                
        ctx_id = 0 if gpu_available else -1
        print(f"Using device: {'GPU (device 0)' if gpu_available else 'CPU'}")
        
        self.app.prepare(ctx_id=ctx_id, det_size=det_size)
        print("Face detection model loaded successfully.")

    def detect_faces(self, frame):
        """
        Detects faces in a BGR frame.
        Returns:
            list of dicts, each with 'bbox' [x1, y1, x2, y2], 'confidence' (float), 'landmarks' [5 points]
        """
        faces = self.app.get(frame)
        results = []
        for face in faces:
            bbox = face.bbox.astype(int)
            results.append({
                'bbox': [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])],
                'confidence': float(face.det_score),
                'landmarks': face.landmark.astype(int).tolist() if face.landmark is not None else None
            })
        return results

if __name__ == '__main__':
    # Test script for Phase 3
    print("--- Phase 3: Testing Face Detection ---")
    detector = FaceDetector()
    
    # Try opening webcam (0)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[WARNING] Could not open webcam (index 0). Creating a synthetic test frame instead.")
        # Create a black frame with a drawn circle to simulate a face-like shape
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(frame, "Webcam Not Available (Mock Frame)", (80, 240), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    else:
        print("[INFO] Webcam opened successfully.")
        ret, frame = cap.read()
        
    print("[INFO] Running detection on current frame...")
    faces = detector.detect_faces(frame)
    print(f"[INFO] Detection finished. Found {len(faces)} face(s).")
    
    for idx, face in enumerate(faces):
        x1, y1, x2, y2 = face['bbox']
        conf = face['confidence']
        print(f"Face {idx+1}: Bounding Box=[{x1}, {y1}, {x2}, {y2}], Confidence={conf:.4f}")
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"Face: {conf:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
    # Write output image
    out_path = "detected_faces_test.jpg"
    cv2.imwrite(out_path, frame)
    print(f"[SUCCESS] Saved detection test output to: {os.path.abspath(out_path)}")
    
    if cap.isOpened():
        cap.release()
    cv2.destroyAllWindows()
