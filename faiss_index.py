import faiss
import numpy as np
import os

class FAISSIndex:
    def __init__(self, dimension=512, index_path=None):
        """
        Initializes the FAISS flat L2 vector index.
        """
        self.dimension = dimension
        self.index_path = index_path
        self.index = None
        
        if index_path and os.path.exists(index_path):
            self.load(index_path)
        else:
            self.index = faiss.IndexFlatL2(self.dimension)

    def add_embeddings(self, embeddings):
        """
        Adds multiple face embedding vectors to the index.
        Args:
            embeddings (numpy.ndarray): float32 array of shape (N, 512)
        """
        # Ensure the array is float32 and contiguous in memory for FAISS C++ wrapper
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.index.add(embeddings)

    def search(self, query_embedding, k=1):
        """
        Searches the index for the k closest embeddings.
        Args:
            query_embedding (numpy.ndarray): shape (512,) or (1, 512)
            k (int): number of neighbors to retrieve
        Returns:
            distances (numpy.ndarray): L2 distances to neighbors, shape (k,)
            indices (numpy.ndarray): index positions of matches in database, shape (k,)
        """
        if len(query_embedding.shape) == 1:
            query_embedding = query_embedding.reshape(1, -1)
            
        query_embedding = np.ascontiguousarray(query_embedding, dtype=np.float32)
        distances, indices = self.index.search(query_embedding, k)
        return distances[0], indices[0]

    def save(self, path):
        """
        Persists the index to disk.
        """
        # Create directories if they do not exist
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        faiss.write_index(self.index, path)
        self.index_path = path

    def load(self, path):
        """
        Loads the index from disk.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"FAISS index file not found at: {path}")
        self.index = faiss.read_index(path)
        self.index_path = path
        
    def reset(self):
        """
        Clears all index contents.
        """
        self.index = faiss.IndexFlatL2(self.dimension)

    @property
    def total_count(self):
        """
        Returns the total number of vectors in the index.
        """
        return self.index.ntotal if self.index else 0
