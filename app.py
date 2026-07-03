from src.pdf_loader import load_pdf
from src.text_splitter import split_text
from src.embedding_generator import EmbeddingGenerator
from src.vector_store import VectorStore
from src.semantic_retriever import SemanticRetriever
from src.prompt_builder import PromptBuilder
from src.llm import LLMClient
from src.vector_store_persistence import VectorStorePersistence



def main():
    pdf_path = r"D:\My_Projects\rag-learning\data\pdf\OOPConcepts.pdf"

    persistence = VectorStorePersistence()

    if persistence.exists(file_path):
        vector_store = persistence.load(file_path)
    else:

        text = load_pdf(pdf_path)

        chunks = split_text(text)

        embedder = EmbeddingGenerator()

        embeddings = embedder.generate_embeddings(chunks)

        vector_store = VectorStore()

        vector_store.add(chunks, embeddings)

        retriever = SemanticRetriever(vector_store, embedder)

        prompt_builder = PromptBuilder()

        llm= LLMClient()

        query = input("Ask a Question: ")

        retrieved_chunks = retriever.retrieve(query)

        prompt = prompt_builder.build_prompt(query, retrieved_chunks)

        answer = llm.generate_response(prompt)

        print("\nAnswer:\n")
        print(answer)


if __name__ == "__main__":
    main()