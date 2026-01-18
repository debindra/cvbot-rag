# RAG System with FAISS and HuggingFace Embeddings

A Retrieval-Augmented Generation (RAG) system that uses FAISS for fast similarity search and HuggingFace embeddings for semantic understanding.

## Features

- ✅ **Free & Local** - No API keys required
- ✅ **Fast Search** - FAISS for efficient similarity search
- ✅ **HuggingFace Embeddings** - Pre-trained embedding models
- ✅ **Streamlit UI** - User-friendly web interface
- ✅ **Supports PDF & DOCX** - Loads documents from `docs/` folder

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure you have documents in the `docs/` folder (PDF or DOCX files)

## Usage

### 1. Ingest Documents (Create Vector Database)

Run the ingestion pipeline to process documents and create the FAISS index:

```bash
python ingestion_pipeline.py
```

This will:
- Load documents from `docs/` folder
- Chunk them into smaller pieces
- Generate embeddings using HuggingFace
- Store in FAISS database at `./faiss_db`

### 2. Query the Database

#### Option A: Streamlit Web App (Recommended)

Launch the interactive web interface:

```bash
streamlit run app.py
```

Then open your browser to the URL shown (usually `http://localhost:8501`)

#### Option B: Command Line

Use the retrieval pipeline:

```bash
python retrieval_pipeline.py
```

## Project Structure

```
RAG/
├── docs/                    # Place your PDF/DOCX files here
├── faiss_db/                # FAISS database (created after ingestion)
├── ingestion_pipeline.py    # Document ingestion script
├── retrieval_pipeline.py   # Command-line retrieval script
├── app.py                   # Streamlit web app
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Configuration

### Embedding Models

Default: `all-MiniLM-L6-v2` (fast, ~80MB)

Other options:
- `all-mpnet-base-v2` - Higher quality, slower (~420MB)
- `intfloat/multilingual-e5-base` - Multilingual support

Change in `ingestion_pipeline.py` and `retrieval_pipeline.py`:
```python
embedding_model="all-MiniLM-L6-v2"  # Change this
```

### Chunking Parameters

In `ingestion_pipeline.py`:
```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,      # Size of each chunk
    chunk_overlap=20     # Overlap between chunks
)
```

## Streamlit App Features

- 🔍 **Interactive Query Interface** - Type questions and get instant results
- ⚙️ **Configurable Search** - Adjust number of results and search type
- 📊 **Results Display** - View documents with metadata
- 📈 **Summary Statistics** - See result counts and averages
- 🎨 **Clean UI** - User-friendly interface

## Troubleshooting

### Database Not Found
If you see "FAISS database not found":
1. Run `python ingestion_pipeline.py` first
2. Ensure `faiss_db/` folder exists

### Import Errors
Make sure all dependencies are installed:
```bash
pip install -r requirements.txt
```

### Pydantic Version Conflicts
This project uses FAISS to avoid Pydantic v1/v2 conflicts. If you encounter issues, ensure:
- `pydantic>=2.7.0` is installed
- FAISS is used (not ChromaDB)

## License

Free to use for personal and commercial projects.
