import numpy as np
from src.similarity import cosine_similarity

class SemanticRetriever:

    def __init__(self, vector_store, embedder):
        self.vector_store = vector_store
        self.embedder = embedder

    def retrieve(self, query, top_k=5):
        query_embedding = self.embedder.generate_embeddings([query])[0]
        embeddings=self.vector_store.get_embeddings()
        chunks=self.vector_store.get_chunks()
        score=cosine_similarity(query_embedding, embeddings)
        top_indices = np.argsort(score)[::-1][:top_k]
        top_indices = top_indices[:top_k]

        retrieved_chunks = []
        for index in top_indices:
            retrieved_chunks.append(chunks[index])
        return retrieved_chunks
