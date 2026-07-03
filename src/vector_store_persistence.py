import os
import pickle
from src.vector_store import VectorStore

class VectorStorePersistence:

    file_path = r"storage\vector_store.pkl"

    def save(self, vector_store, file_path=None):
        if file_path is None:
            file_path = self.file_path
        data={
            "chunks": vector_store.get_chunks(),
            "embeddings": vector_store.get_embeddings()

        }
        with open(file_path, "wb") as f:
            pickle.dump(data, f)

    def load(self, file_path):
        with open(file_path, "rb") as f:
            data = pickle.load(f)
        vector_store = VectorStore()
        vector_store.add(data["chunks"], data["embeddings"])
        return vector_store

    def exists(self, file_path):
        return os.path.exists(file_path)