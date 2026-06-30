import numpy as np

def cosine_similarity(query_embedding, embeddings):
    query_norm=np.linalg.norm(query_embedding)
    embeddings_norm=np.linalg.norm(embeddings, axis=1)
    similarity=np.dot(embeddings, query_embedding)/(embeddings_norm*query_norm)
    return similarity