import fitz

def load_pdf(pdf_path):
    try:
        document = fitz.open(pdf_path)
        text=""
        for page in document:
            text+=page.get_text()+"\n"
    
        document.close()
        return text
    
    except Exception as e:
        print(f"Error loading PDF: {e}")
        return None

if __name__=="__main__":
    pdf_path=r"D:\My_Projects\rag-learning\data\pdf\OOPConcepts.pdf"
    extracted_text=load_pdf(pdf_path)
    print(extracted_text[:1000])