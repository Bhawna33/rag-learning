from src.pdf_loader import load_pdf
from src.text_splitter import split_text
from src.embedding_generator import EmbeddingGenerator
from src.vector_store import VectorStore
from src.vector_store_persistence import VectorStorePersistence
from src.semantic_retriever import SemanticRetriever
from src.prompt_builder import PromptBuilder
from src.llm import LLMClient


def main():
    pdf_path = r"D:\My_Projects\rag-learning\data\pdf\OOPConcepts.pdf"
    vector_store_path = r"storage\vector_store.pkl"

    # Initialize components
    embedder = EmbeddingGenerator()
    persistence = VectorStorePersistence()

    # Load or create vector store
    if persistence.exists(vector_store_path):
        print("Loading existing vector store...")
        vector_store = persistence.load(vector_store_path)
    else:
        print("Creating vector store for the first time...")

        text = load_pdf(pdf_path)
        chunks = split_text(text)
        embeddings = embedder.generate_embeddings(chunks)

        vector_store = VectorStore()
        vector_store.add(chunks, embeddings)

        persistence.save(vector_store, vector_store_path)
        print("Vector store saved successfully!")

    # Initialize remaining components
    retriever = SemanticRetriever(vector_store, embedder)
    prompt_builder = PromptBuilder()
    llm = LLMClient()

    # Ask user for a query
    query = input("Ask a Question: ")

    # Retrieve relevant chunks
    retrieved_chunks = retriever.retrieve(query)

    # Build prompt
    prompt = prompt_builder.build_prompt(query, retrieved_chunks)

    # Generate response
    answer = llm.generate_response(prompt)

    print("\nAnswer:\n")
    print(answer)


if __name__ == "__main__":
    main()