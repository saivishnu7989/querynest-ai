# QueryNest AI

**Your Documents. Your Knowledge. Your AI Assistant.**

QueryNest AI is a document-based AI assistant built using Retrieval-Augmented Generation (RAG). It is designed to allow users to ask natural-language questions about their PDF documents and retrieve relevant information using semantic search.

The project focuses on building a custom RAG pipeline from scratch to understand the underlying concepts and implementation of document retrieval systems without depending on high-level frameworks such as LangChain.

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
FAISS Vector Database
     |
     v
Vector Persistence
     |
     v
Semantic Similarity Search
     |
     v
Relevant Document Chunks
     |
     v
LLM Response Generation (Planned)
     |
     v
Context-Grounded Answers (Planned)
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
- Used the `all-MiniLM-L6-v2` pretrained model.
- Generated 384-dimensional embedding vectors.
- Implemented normalized embeddings.
- Added document chunk embedding support.
- Implemented user query embedding generation.
- Preserved chunk metadata alongside embeddings.
- Added unit tests using mocked models.

### Phase 4 - FAISS Vector Database and Similarity Search

- Integrated FAISS for vector indexing and storage.
- Implemented a custom FAISS vector store.
- Used `IndexFlatIP` for exact inner-product similarity search.
- Normalized document and query embeddings for cosine-similarity-based retrieval.
- Implemented configurable Top-K retrieval.
- Preserved document chunk metadata during retrieval.
- Added input validation and error handling.
- Implemented FAISS index persistence using `faiss.write_index()` and `faiss.read_index()`.
- Stored chunk metadata separately in JSON format.
- Implemented saving and loading of the vector database.
- Verified retrieval using an actual PDF document.

## Technology Stack

| Component              | Technology                        |
| ---------------------- | --------------------------------- |
| Programming Language   | Python                            |
| PDF Processing         | PyMuPDF                           |
| Numerical Computing    | NumPy                             |
| Embedding Model        | Sentence Transformers             |
| Embedding Architecture | all-MiniLM-L6-v2                  |
| Vector Database        | FAISS                             |
| Similarity Search      | Inner Product / Cosine Similarity |
| Metadata Storage       | JSON                              |
| Testing                | Python unittest                   |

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
|   |   |-- __init__.py
|   |   |-- embedder.py
|   |
|   |-- vectorstore/
|       |-- __init__.py
|       |-- faiss_store.py
|
|-- tests/
|   |-- test_text_chunker.py
|   |-- test_embedder.py
|   |-- test_faiss_store.py
|   |-- test_faiss_persistence.py
|
|-- examples/
|   |-- phase1_phase2_demo.py
|   |-- phase_3_phase_4_demo.py
|
|-- data/
|   |-- uploads/
|   |-- vector_store/
|
|-- requirements.txt
|-- .gitignore
|-- README.md
```

Note: Uploaded PDF documents and generated vector database files are kept locally and excluded from Git.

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

### 6. Run the PDF retrieval demonstration

Place a PDF document inside `data/uploads/` and update the PDF path in the demonstration script if necessary.

```bash
python -m examples.phase_3_phase_4_demo
```

On the first execution, the application extracts the PDF text, generates chunks and embeddings, builds the FAISS index, and saves the vector database.

On subsequent executions, it loads the saved vector database and performs semantic retrieval without regenerating document embeddings.

## Vector Database Persistence

QueryNest AI stores its FAISS index and chunk metadata separately.

```text
data/
|
|-- vector_store/
    |-- index.faiss
    |-- metadata.json
```

- `index.faiss`: Stores the document embedding vectors.
- `metadata.json`: Stores the corresponding document text and metadata.

This allows the application to reuse previously generated document embeddings across executions.

## Testing

The project uses Python's built-in `unittest` framework.

The current test suite covers:

- PDF text chunking and metadata preservation.
- Embedding generation and validation.
- FAISS vector storage and similarity search.
- Top-K retrieval and input validation.
- Saving and loading the FAISS index.
- Persistence and metadata integrity.

**Current verified test count: 41 passing tests.**

## Planned Features

- LLM integration for context-grounded answer generation.
- Source and page references in generated answers.
- Interactive Streamlit interface.
- Multi-document support.
- End-to-end question-answering workflow.

## Development Approach

QueryNest AI is developed incrementally, with each phase implementing a core component of the RAG pipeline.

The objective is to understand and implement the retrieval pipeline from scratch before integrating higher-level frameworks.

## Project Status

**Completed:** Phase 1 - PDF Ingestion

**Completed:** Phase 2 - Text Chunking

**Completed:** Phase 3 - Semantic Embeddings

**Completed:** Phase 4 - FAISS Vector Database, Similarity Search and Persistence

**Next Stage:** LLM Integration and Context-Grounded Answer Generation

## Author

Sai Vishnu Vardhan Reddy
