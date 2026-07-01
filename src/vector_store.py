import numpy as np


class VectorStore:
    def __init__(self):
        self.chunks = []
        self.embeddings = None

    def add(self, chunks, embeddings):
        self.chunks = chunks
        self.embeddings = np.array(embeddings)

    def get_chunks(self):
        return self.chunks

    def get_embeddings(self):
        return self.embeddings