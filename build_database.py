import os
import sys
import numpy as np
import json

# Set custom model directory inside the project to keep everything contained
os.environ['INSIGHTFACE_HOME'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.insightface')

from embedding_extractor import EmbeddingExtractor
from faiss_index import FAISSIndex

def build_database(known_faces_dir='known_faces', database_dir='database'):
    """
    Scans the known_faces directory, extracts face embeddings,
    saves the database, and builds/updates the FAISS index.
    """
    os.makedirs(database_dir, exist_ok=True)
    os.makedirs(known_faces_dir, exist_ok=True)
    
    embeddings = []
    labels = []
    
    # Check if there are directories inside known_faces
    subdirs = [d for d in os.listdir(known_faces_dir) if os.path.isdir(os.path.join(known_faces_dir, d))]
    
    if not subdirs:
        print(f"[WARNING] No registered user directories found in '{known_faces_dir}'.")
        print("[INFO] Creating empty database files for initialization.")
        
        # Save empty database structures
        np.save(os.path.join(database_dir, 'embeddings.npy'), np.empty((0, 512), dtype=np.float32))
        np.save(os.path.join(database_dir, 'labels.npy'), np.array([], dtype=str))
        with open(os.path.join(database_dir, 'labels.json'), 'w') as f:
            json.dump([], f)
            
        # Create empty FAISS index
        faiss_idx = FAISSIndex(dimension=512)
        faiss_idx.save(os.path.join(database_dir, 'faces.index'))
        print("[SUCCESS] Initialized empty FAISS index and databases.")
        return

    # Initialize the extractor (only if we have faces to process, to save time/ram during script imports)
    extractor = EmbeddingExtractor()
    
    print(f"[INFO] Scanning '{known_faces_dir}' for face profiles...")
    for person_name in subdirs:
        person_dir = os.path.join(known_faces_dir, person_name)
        print(f"[INFO] Processing images for: {person_name}")
        
        for img_name in os.listdir(person_dir):
            if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
                
            img_path = os.path.join(person_dir, img_name)
            print(f"  Extracting embedding for '{img_name}'...")
            try:
                emb = extractor.extract_embedding(img_path)
                if emb is not None:
                    embeddings.append(emb)
                    labels.append(person_name)
                    print("    Success!")
                else:
                    print(f"    [WARNING] No face found in '{img_path}'. Skipping.")
            except Exception as e:
                print(f"    [ERROR] Failed to process '{img_path}': {e}")
                
    if len(embeddings) == 0:
        print("[WARNING] No face embeddings could be extracted from image directories.")
        # Create empty files
        np.save(os.path.join(database_dir, 'embeddings.npy'), np.empty((0, 512), dtype=np.float32))
        np.save(os.path.join(database_dir, 'labels.npy'), np.array([], dtype=str))
        with open(os.path.join(database_dir, 'labels.json'), 'w') as f:
            json.dump([], f)
            
        faiss_idx = FAISSIndex(dimension=512)
        faiss_idx.save(os.path.join(database_dir, 'faces.index'))
        print("[SUCCESS] Initialized empty index files.")
        return

    # Convert to numpy arrays
    embeddings = np.array(embeddings, dtype=np.float32)
    labels = np.array(labels)
    
    # Save paths
    embeddings_path = os.path.join(database_dir, 'embeddings.npy')
    labels_path = os.path.join(database_dir, 'labels.npy')
    labels_json_path = os.path.join(database_dir, 'labels.json')
    
    # Write to files
    np.save(embeddings_path, embeddings)
    np.save(labels_path, labels)
    
    with open(labels_json_path, 'w') as f:
        json.dump(labels.tolist(), f)
        
    print(f"[SUCCESS] Saved {len(embeddings)} face embedding vectors to '{embeddings_path}'")
    print(f"[SUCCESS] Saved labels mapping to '{labels_path}' and '{labels_json_path}'")
    
    # Build and write FAISS Index
    print("[INFO] Building FAISS flat index...")
    index_path = os.path.join(database_dir, 'faces.index')
    faiss_idx = FAISSIndex(dimension=512)
    faiss_idx.add_embeddings(embeddings)
    faiss_idx.save(index_path)
    print(f"[SUCCESS] FAISS Index populated with {faiss_idx.total_count} face vectors and saved to '{index_path}'")

if __name__ == '__main__':
    build_database()
