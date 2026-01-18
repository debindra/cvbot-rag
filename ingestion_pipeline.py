import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.document_loaders import UnstructuredWordDocumentLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings  # Free, local embeddings
from langchain_community.vectorstores import FAISS  # FAISS vector store
from langchain_community.document_loaders import DirectoryLoader
from dotenv import load_dotenv
load_dotenv()

def load_cvs(folder_path="docs"):
    """Load the CVs from the docs directory"""
    print(f"Loading CVs from {folder_path}")
    
    # Check if docs directory exists
    if not os.path.exists(folder_path):
        print(f"Directory {folder_path} does not exist")
        return []
    
    # Load the CVs - load each file type separately with error handling
    files = []
    
    # Load PDF files with error handling per file
    pdf_loader = DirectoryLoader(
        path=folder_path,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        recursive=True
    )
    pdf_count = 0
    try:
        for doc in pdf_loader.lazy_load():
            files.append(doc)
            pdf_count += 1
    except Exception as e:
        print(f"Warning: Error loading PDF file: {str(e)}")
        print("Continuing with other files...")
    print(f"Successfully loaded {pdf_count} PDF file(s)")
    
    # Load DOCX files with error handling per file
    docx_loader = DirectoryLoader(
        path=folder_path,
        glob="**/*.docx",
        loader_cls=UnstructuredWordDocumentLoader,
        recursive=True
    )
    docx_count = 0
    try:
        for doc in docx_loader.lazy_load():
            files.append(doc)
            docx_count += 1
    except Exception as e:
        print(f"Warning: Error loading DOCX file: {str(e)}")
        print("Continuing with other files...")
    print(f"Successfully loaded {docx_count} DOCX file(s)")
     
    print(f"Loaded {len(files)} CVs")

    if len(files) == 0:
        raise FileNotFoundError(f"No CVs found in the directory {folder_path}")

    
    for i, file in enumerate(files):
        print(f"Processing {i+1} of {len(files)} files")
        print(file.page_content)
        print("-"*100)

        text = file.page_content
        text = text.replace("\n", " ")
        text = text.replace("\t", " ")
        text = text.replace("\r", " ")
        text = text.replace("  ", " ")
        text = text.replace("  ", " ")
        # Save the cleaned text back to the document
        file.page_content = text
    return files

def chunk_files(files):
    """Chunk the files into smaller chunks"""
    print(f"Chunking {len(files)} files")
    # chunk_overlap must be smaller than chunk_size
    # Typical values: chunk_size=1000, chunk_overlap=200
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
    chunks = text_splitter.split_documents(files)
    print(f"Successfully chunked {len(chunks)} chunks")
    return chunks

def store_in_vector_db(chunks, persist_directory="./faiss_db", embedding_model="all-MiniLM-L6-v2"):
    """Store the chunks in FAISS vector database using HuggingFace embeddings (FREE, local)
    
    Args:
        chunks: List of document chunks to store
        persist_directory: Directory to save the FAISS index (default: "./faiss_db")
        embedding_model: HuggingFace embedding model name (default: "all-MiniLM-L6-v2")
    
    Recommended free embedding models:
    - "all-MiniLM-L6-v2": Fast, small (~80MB), good quality (DEFAULT)
    - "all-mpnet-base-v2": Higher quality, slower (~420MB)
    - "sentence-transformers/all-MiniLM-L6-v2": Same as above with full path
    - "intfloat/multilingual-e5-base": For multilingual support
    
    All models are free, run locally (no API key needed), and work offline.
    FAISS is used for fast similarity search and works seamlessly with Pydantic v2.
    """
    print(f"Storing {len(chunks)} chunks in FAISS vector database")
    print(f"Using embedding model: {embedding_model}")
    
    # Initialize HuggingFace embeddings (FREE, local, no API key required)
    embedding = HuggingFaceEmbeddings(
        model_name=embedding_model,
        model_kwargs={'device': 'cpu'},  # Use 'cuda' if you have GPU
        encode_kwargs={'normalize_embeddings': True}  # Normalize for better similarity search
    )
    
    # Create FAISS vector store from documents
    vector_db = FAISS.from_documents(chunks, embedding)
    
    # Save FAISS index to disk for later retrieval
    vector_db.save_local(persist_directory)
    
    print(f"Successfully stored {len(chunks)} chunks in FAISS DB at {persist_directory}")
    print(f"FAISS index saved. You can load it later using FAISS.load_local()")
    
    return vector_db

def main():
    #1. Load the files from doc folder
    files = load_cvs(folder_path="docs")

    #2. Chunking the files
    chunks = chunk_files(files)
    
    #3. Embedding and storing in Vector DB
    vector_db = store_in_vector_db(chunks)
    pass

if __name__ == "__main__":
    main()