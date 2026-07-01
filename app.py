from src.pdf_loader import load_pdf
from src.text_splitter import split_text
from src.embedding_generator import EmbeddingGenerator
from src.vector_store import VectorStore
from src.semantic_retriever import SemanticRetriever



def main():
    pdf_path = r"D:\My_Projects\rag-learning\data\pdf\OOPConcepts.pdf"

    text = load_pdf(pdf_path)

    chunks = split_text(text)

    embedder = EmbeddingGenerator()

    embeddings = embedder.generate_embeddings(chunks)

    store = VectorStore()
    store.add(chunks, embeddings)

    retriever = SemanticRetriever(store, embedder)
    query = input("Ask a Question: ")
    results=retriever.retrieve(query)

    print("\nTop Retrieved Chunks:\n")

    for i, chunk in enumerate(results, start=1):
        print(f"----- Chunk {i} -----")
        print(chunk)
        print()



if __name__ == "__main__":
    main()