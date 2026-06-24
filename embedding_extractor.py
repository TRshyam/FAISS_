import cv2
import numpy as np
import os
import sys

# Set custom model directory inside the project to keep everything contained
os.environ['INSIGHTFACE_HOME'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.insightface')

from insightface.app import FaceAnalysis

class EmbeddingExtractor:
    def __init__(self, model_name='buffalo_l', providers=['CUDAExecutionProvider', 'CPUExecutionProvider']):
        """
        Initializes the InsightFace FaceAnalysis module.
        Since embedding extraction requires aligned face crops, we load both 'detection' and 'recognition' modules.
        """
        print(f"Loading face embedding model: {model_name}...")
        self.app = FaceAnalysis(name=model_name, allowed_modules=['detection', 'recognition'], providers=providers)
        
        # Check if CUDA is actually available in ONNX Runtime to bind correctly
        gpu_available = False
        if providers and 'CUDAExecutionProvider' in providers:
            import onnxruntime as ort
            if 'CUDAExecutionProvider' in ort.get_available_providers():
                gpu_available = True
                
        self.gpu_available = gpu_available
        ctx_id = 0 if gpu_available else -1
        print(f"Using device: {'GPU (device 0)' if gpu_available else 'CPU'}")
        
        self.app.prepare(ctx_id=ctx_id, det_size=(640, 640))
        print("Face embedding model loaded successfully.")

    def extract_embedding(self, frame_or_path):
        """
        Extracts face embedding from a frame (BGR numpy array) or a file path.
        Returns:
            numpy.ndarray: A 512-dimensional L2-normalized embedding, or None if no face is found.
        """
        if isinstance(frame_or_path, str):
            if not os.path.exists(frame_or_path):
                print(f"[ERROR] Image path does not exist: {frame_or_path}")
                return None
            img = cv2.imread(frame_or_path)
            if img is None:
                print(f"[ERROR] Failed to read image from path: {frame_or_path}")
                return None
        else:
            img = frame_or_path

        faces = self.app.get(img)
        if len(faces) == 0:
            return None

        # If multiple faces are present in the registration image, select the largest one
        largest_face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        
        # Get the normalized embedding (512-dimensional float32 vector)
        embedding = getattr(largest_face, 'normed_embedding', None)
        if embedding is None:
            # Fallback if normed_embedding is not computed
            embedding = largest_face.embedding
            if embedding is not None:
                norm = np.linalg.norm(embedding)
                if norm > 0:
                    embedding = embedding / norm

        return embedding

if __name__ == '__main__':
    # Test script for Phase 4
    print("--- Phase 4: Testing Embedding Extraction ---")
    extractor = EmbeddingExtractor()
    
    # Create a synthetic image for testing if face.jpg doesn't exist
    test_img_path = "face.jpg"
    if not os.path.exists(test_img_path):
        print(f"[WARNING] '{test_img_path}' not found. Generating a dummy colored face image for script compatibility...")
        # Create a basic image and draw a face-like sketch to make it valid for detector (or at least try)
        dummy_img = np.zeros((480, 480, 3), dtype=np.uint8) + 128
        # We write a helper warning
        print(f"[INFO] Please place a real image with a face at '{os.path.abspath(test_img_path)}' to extract a valid embedding.")
        cv2.imwrite(test_img_path, dummy_img)

    print(f"[INFO] Extracting embedding from '{test_img_path}'...")
    emb = extractor.extract_embedding(test_img_path)
    
    if emb is not None:
        print("[SUCCESS] Embedding extracted successfully!")
        print(f"Embedding shape: {emb.shape}")
        print(f"Data type: {emb.dtype}")
        print(f"First 5 values: {emb[:5]}")
        # Save to file
        save_path = "embedding.npy"
        np.save(save_path, emb)
        print(f"[SUCCESS] Saved embedding to '{os.path.abspath(save_path)}'")
    else:
        print("[FAILED] No face detected in the image. Embedding extraction failed.")
        print("[TIP] Make sure 'face.jpg' is a clear photo containing a front-facing human face.")
