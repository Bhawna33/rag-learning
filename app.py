from src.pdf_loader import load_pdf
from src.text_splitter import split_text

def main():
    pdf_path= r"D:\My_Projects\rag-learning\data\pdf\OOPConcepts.pdf"
    text=load_pdf(pdf_path)
    chunks=split_text(text)
    print(f"Total chunk:{len(chunks)}")
    print("\nFirst chunk:\n")
    print(chunks[0])

if __name__=="__main__":
    main()