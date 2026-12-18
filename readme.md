# Semantic Search with Metadata Filtering

A Python-based semantic search project for scientific research papers, journals, and other computer science and physics documents. It extracts text from PDF, DOCX, and TXT files, splits the text into overlapping chunks, creates vector embeddings, stores them in Qdrant, and retrieves relevant passages using semantic similarity.

## Features

- Extracts text from PDF, DOCX, and TXT documents.
- Splits extracted text into chunks of 500 tokens with 100-token overlap.
- Stores document metadata such as filename, document ID, file type, page/section, and chunk index.
- Generates 384-dimensional embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
- Stores vectors and metadata in a local Qdrant collection.
- Uses cosine similarity and an HNSW index for vector search.
- Supports metadata-filtered search, such as searching only PDF documents.
- Prints the source document, page/section, similarity score, and a text snippet.

## Project Structure

```text
18-12-26-feature-semantic-search/
│
├── data/
│   ├── pdf/                 # PDF research papers
│   ├── docx/                # Word documents
│   └── txt/                 # Text documents
│
├── src/
│   ├── __init__.py
│   ├── extract.py            # Extract text from source documents
│   ├── chunk.py              # Split text and attach metadata
│   ├── main.py               # Generate chunks.jsonl
│   ├── embed.py              # Generate and cache embeddings
│   ├── store_search.py        # Qdrant storage and semantic search
│   └── test_search.py         # Ten-query manual search evaluation
│
├── cache/
│   └── embeddings/            # Cached individual embeddings
│
├── chunks.jsonl               # Extracted text chunks and metadata
├── embeddings.npz             # Embedding vectors and matching chunk IDs
├── qdrant_db/                 # Local Qdrant database (created at runtime)
├── requirements.txt
└── README.md
```

> `store_search.py` and `test_search.py` are added for the metadata storage and search task.

## Requirements

- Python 3.10 or later
- pip
- Internet connection for the first download of the Sentence Transformers model

## Setup

### 1. Clone or extract the project

Open the project folder in VS Code.

### 2. Create a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
pip install qdrant-client
```

Add `qdrant-client` to `requirements.txt` so it is included in the project dependencies:

```text
qdrant-client
```

## How to Run

Run commands from the project root directory (the directory containing `data/`, `src/`, and `requirements.txt`).

### Step 1: Add documents

Place source documents in the appropriate folders:

- `data/pdf/`
- `data/docx/`
- `data/txt/`

Supported file extensions are `.pdf`, `.docx`, and `.txt`.

### Step 2: Extract text and create chunks

```bash
python -m src.main
```

This creates `chunks.jsonl`. Each chunk contains its text and metadata, including:

- `chunk_id`
- `text`
- `section`
- `chunk_index`
- `document_id`
- `filename`
- `file_type`
- token positions and token count

For PDF documents, `section` is the PDF page number. For DOCX and TXT documents, the section is set to `1`.

### Step 3: Generate embeddings

```bash
python -m src.embed
```

This creates `embeddings.npz`, containing:

- `embeddings`: the vector for each chunk
- `chunk_ids`: the corresponding chunk IDs in the same order

The embedding model is `sentence-transformers/all-MiniLM-L6-v2`, which produces 384-dimensional vectors. Embeddings are normalized and cached locally to avoid recomputing unchanged chunks.

### Step 4: Store vectors and metadata in Qdrant

```bash
python -m src.store_search
```

The storage script should:

1. Read `chunks.jsonl`.
2. Read the vectors and chunk IDs from `embeddings.npz`.
3. Create the Qdrant collection.
4. Configure cosine distance and HNSW indexing.
5. Create payload indexes for metadata fields used in filters.
6. Upload each vector with its metadata payload.
7. Run a sample semantic search and a PDF-filtered search.

The local Qdrant database is saved in `qdrant_db/`.

### Step 5: Run the ten-query search test

```bash
python -m src.test_search
```

The test script runs ten manually selected queries with `top_k=3`, then runs a metadata-filtered query restricted to PDF documents.

## Search Function

The search interface is:

```python
search(query, top_k=3, filters=None)
```

Parameters:

- `query`: Natural-language search query.
- `top_k`: Maximum number of matching chunks to return.
- `filters`: Optional metadata conditions, for example `{"file_type": "PDF"}`.

Example:

```python
from src.store_search import search

# Normal semantic search
search(
    query="How are transformer models used in natural language processing?",
    top_k=3
)

# Search only PDF documents
search(
    query="What are the applications of machine learning?",
    top_k=3,
    filters={"file_type": "PDF"}
)
```

Each result displays:

- Source filename
- Page/section number
- Similarity score
- Text snippet

## Manual Evaluation

Run ten queries and inspect the top three returned chunks for each query. Mark a query as relevant (`Y`) when at least one of the top three results contains the correct/relevant document or passage. Otherwise, mark it `N`.

| Query                                                 | Best result relevant (Y/N) |
| ----------------------------------------------------- | -------------------------- |
| What is machine learning?                             | Y                          |
| How does deep learning work?                          | N                          |
| What are the applications of artificial intelligence? | Y                          |
| Explain neural networks and their architecture.       | N                          |
| What is natural language processing?                  | Y                          |
| How does a transformer model work?                    | Y                          |
| What is quantum computing?                            | Y                          |
| Explain the concept of quantum mechanics.             | Y                          |
| What are the applications of computer vision?         | N                          |
| How does data mining work?                            | N                          |

Do not decide relevance from the score alone. Read the returned snippets and compare them with the intent of each query.

## Metadata and Page Number Notes

- `file_type` values are uppercase, such as `PDF`, `DOCX`, and `TXT`.
- The PDF page number is stored from the extractor's `section` field.
- DOCX and TXT documents currently use section `1`; this is not a physical page number.
- Metadata filter keys must match the payload keys stored in Qdrant exactly.
- If you add another filter field, create a corresponding Qdrant payload index when appropriate.

## Notes

- The first run of the embedding step downloads the model and may take some time.
- The Qdrant local database and generated embedding files are runtime outputs.
- If you change the source documents, rerun the extraction and embedding steps before rebuilding the Qdrant collection.
- Keep the `chunks.jsonl` order and `embeddings.npz` chunk ID order aligned.
