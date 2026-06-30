from src.pdf_loader import load_pdf
from src.text_splitter import split_text
from src.embedding_generator import EmbeddingGenerator


def main():
    pdf_path = r"D:\My_Projects\rag-learning\data\pdf\OOPConcepts.pdf"

    text = load_pdf(pdf_path)

    chunks = split_text(text)

    embedder = EmbeddingGenerator()

    embeddings = embedder.generate_embeddings(chunks)


    print(f"Total Chunks: {len(chunks)}")
    print(f"Embedding Shape: {embeddings.shape}")
    print(type(embeddings))
    print(type(embeddings[0]))


if __name__ == "__main__":
    main()