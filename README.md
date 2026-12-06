# QueryNest AI

**Your Documents. Your Knowledge. Your AI Assistant.**

QueryNest AI is a document-based AI assistant built using
Retrieval-Augmented Generation (RAG). It enables users to
ask natural-language questions about their PDF documents
and receive context-grounded answers.

The project focuses on building a custom RAG pipeline
from scratch to understand the underlying concepts
and implementation of document retrieval systems.

## Project Architecture

```text
PDF Documents
     |
     v
PDF Text Extraction
     |
     v
Text Chunking
     |
     v
Semantic Embeddings
     |
     v
Vector Database (Planned)
     |
     v
Similarity Search (Planned)
     |
     v
LLM Response Generation (Planned)
     |
     v
Context-Grounded Answers
```

## Implemented Features

### Phase 1 - Project Initialization and PDF Ingestion

- Initialized the Python project structure.
- Implemented PDF text extraction using PyMuPDF.
- Extracted text page by page.
- Preserved page-level source information.
- Added input validation and error handling.

### Phase 2 - Text Preprocessing and Chunking

- Implemented custom text chunking.
- Added configurable chunk size and overlap.
- Preserved document source and page metadata.
- Generated unique chunk identifiers.
- Added unit tests for chunking functionality.

### Phase 3 - Semantic Embeddings

- Integrated Sentence Transformers.
- Implemented text embedding generation.
- Used all-MiniLM-L6-v2 pretrained model.
- Generated 384-dimensional embedding vectors.
- Implemented normalized embeddings.
- Added document chunk embedding support.
- Implemented user query embedding generation.
- Preserved chunk metadata alongside embeddings.
- Added unit tests using mocked models.

## Planned Features

- FAISS vector indexing and storage.
- Semantic similarity search.
- Retrieval of relevant document chunks.
- LLM integration for answer generation.
- Source and page references in responses.
- Interactive Streamlit interface.
- Multi-document support.

## Technology Stack

- **Language:** Python
- **PDF Processing:** PyMuPDF
- **Numerical Computing:** NumPy
- **Embedding Model:** Sentence Transformers
- **Embedding Model Architecture:** all-MiniLM-L6-v2
- **Testing:** Python unittest

### Planned Technologies

- FAISS
- Groq API
- Streamlit

## Project Structure

```text
querynest-ai/
|
|-- src/
|   |-- ingestion/
|   |   |-- __init__.py
|   |   |-- pdf_loader.py
|   |
|   |-- preprocessing/
|   |   |-- __init__.py
|   |   |-- text_chunker.py
|   |
|   |-- embeddings/
|       |-- __init__.py
|       |-- embedder.py
|
|-- tests/
|   |-- test_text_chunker.py
|   |-- test_embedder.py
|
|-- requirements.txt
|-- README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/saivishnu7989/querynest-ai.git
cd querynest-ai
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Run unit tests

```bash
python -m unittest discover -s tests -v
```

## Development Approach

QueryNest AI is being developed incrementally,
with each phase implementing a core component
of the RAG pipeline.

The goal is to build the retrieval pipeline
from scratch before integrating higher-level
frameworks.

## Project Status

**Current Stage:** Phase 3 - Semantic Embeddings Completed.

**Next Stage:** Phase 4 - Vector Database and Similarity Search.

## Author

Sai Vishnu Vardhan Reddy
