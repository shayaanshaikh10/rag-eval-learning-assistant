import os
import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings.sentence_transformer import SentenceTransformerEmbeddings

# Configure directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_DB_DIR = os.path.join(BASE_DIR, "chroma_db")
DATA_DIR = os.path.join(BASE_DIR, "data")

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extracts text from a given PDF file using pdfplumber with fallback handling."""
    if not os.path.exists(pdf_path) or os.path.getsize(pdf_path) == 0:
        print(f"[WARNING] {pdf_path} is empty (0 bytes) or does not exist. Skipping.")
        return ""
        
    print(f"Extracting text from {pdf_path}...")
    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                page_text = page.extract_text()
                if page_text:
                    text += f"\n--- Page {i+1} ---\n" + page_text
    except Exception as e:
        print(f"[ERROR] Error reading PDF {pdf_path}: {e}")
        return ""
    return text

def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list:
    """Splits the text into manageable chunks for embeddings."""
    print(f"Chunking text (size: {chunk_size}, overlap: {chunk_overlap})...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )
    chunks = text_splitter.split_text(text)
    print(f"Created {len(chunks)} chunks.")
    return chunks

def store_in_chromadb(chunks: list, collection_name: str = "course_materials"):
    """Generates embeddings and stores the chunks in ChromaDB."""
    print("Initializing embedding model (sentence-transformers/all-MiniLM-L6-v2)...")
    embedding_function = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    
    print(f"Storing chunks in ChromaDB at {CHROMA_DB_DIR}...")
    db = Chroma.from_texts(
        texts=chunks,
        embedding=embedding_function,
        persist_directory=CHROMA_DB_DIR,
        collection_name=collection_name
    )
    db.persist()
    print("Storage complete.")
    return db

def ingest_pdf(pdf_path: str, collection_name: str = "course_materials"):
    if not os.path.exists(pdf_path):
        print(f"Error: {pdf_path} does not exist.")
        return
    text = extract_text_from_pdf(pdf_path)
    if not text.strip():
        print(f"[WARNING] No text extracted from {pdf_path}. Skipping storage.")
        return
    chunks = chunk_text(text)
    store_in_chromadb(chunks, collection_name)

def ingest_all_pdfs_in_data():
    """Finds and ingests all PDF files in the data directory."""
    if not os.path.exists(DATA_DIR):
        print(f"Data directory not found: {DATA_DIR}")
        return
    
    pdf_files = [f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf")]
    if not pdf_files:
        print(f"No PDF files found in {DATA_DIR}")
        return
    
    print(f"Found {len(pdf_files)} PDF(s) in data directory:")
    for pdf_file in pdf_files:
        full_path = os.path.join(DATA_DIR, pdf_file)
        print(f"\nProcessing: {pdf_file}")
        ingest_pdf(full_path)

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        target = sys.argv[1]
        if os.path.isfile(target):
            ingest_pdf(target)
        elif target == "--all":
            ingest_all_pdfs_in_data()
        else:
            print(f"File not found: {target}")
    else:
        ingest_all_pdfs_in_data()
