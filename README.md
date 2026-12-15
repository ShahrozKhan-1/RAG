# Financial Documents RAG

A retrieval-augmented generation (RAG) chatbot for questions about central-bank
and economic-statistics PDFs. The repository includes an interactive
Streamlit interface and a command-line version that use the same retrieval,
reranking, and Gemini generation pipeline.

## Requirements

- Python 3.12
- A Gemini API key and model name
- A local model runtime exposing the embedding endpoint configured below
- The Python dependencies in `requirements.txt`

## Setup on Windows

From the project directory, create and activate a virtual environment and
install the dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```dotenv
GEMINI_MODEL=your-gemini-model
GEMINI_API_KEY=your-gemini-api-key
EMBEDDING_API_URL=http://localhost:12434/engines/llama.cpp/v1/embeddings
EMBEDDING_MODEL_NAME=ai/nomic-embed-text-v1.5
```

`GEMINI_MODEL` and `GEMINI_API_KEY` configure text generation. The embedding
URL and model name are read from `EMBEDDING_API_URL` and
`EMBEDDING_MODEL_NAME`. Start the configured local model runtime before
ingesting documents or asking questions. The `.env` file is excluded from
version control; do not commit credentials.

The supplied [Docker Compose configuration](./docker-compose.yaml) declares
Qwen3 and Nomic models for compatible model-enabled Compose environments. The
Python application currently uses Gemini for generation and the configured
local service for embeddings.

## Index PDF documents

Place PDF files in `data/`, then run:

```powershell
python -m rag.ingestion
```

Enter the PDF path when prompted. The extraction routes live in `rag/ingestion.py`.

- PyMuPDF reads word coordinates and reconstructs regular numeric grids.
  A document-specific font repair runs in memory for the included FY25 PDF.
- PyMuPDF4LLM provides document order, prose, mixed tables and page references.
  A native grid replaces a single matching HTML table only when its structure
  passes validation and it retains the standalone numeric cells.
- RapidOCR runs selectively when the layout parser requests OCR. It uses
  ONNX Runtime and a 3,000-candidate detection limit. Its first run may
  download model files.

The `extraction_method` metadata records the chosen route. Ingestion merges
headings, splits oversized chunks, generates embeddings, and stores text,
metadata, and vectors in `chroma_db/`.

Chunk and table IDs include a hash of the resolved PDF path. Reingesting
the same path replaces its indexed content. Moving or renaming a PDF creates
a separate document. Call `save_to_chroma` with all chunks for each source
in a single call. It handles batching internally and removes obsolete IDs
only after all batches succeed. Writes across batches are not transactional.
To update older indexes, reingest the PDFs from their original paths.

## Start the Streamlit chatbot

From the project root, run:

```powershell
streamlit run app.py
```

The app opens in a browser. Ask a question in the input at the bottom of the
page. Chats are saved locally in `local_state/chats.sqlite3`. Use **Saved chats** to
reopen a conversation after a reload or restart. **New chat** starts with empty
memory and keeps earlier chats in the library. This library is intended for one
user on a trusted local machine.

The assistant can recall earlier messages directly and carry subjects, units,
and exclusions into document follow-ups. Long conversations use a cached summary
plus recent messages within an estimated 4,000-token working budget. Exact recall
uses the full transcript. Financial answers still require freshly retrieved PDF
evidence. Pending questions and backend failures remain visible after reopening.

The interface calls the shared RAG functions in `rag/pipeline.py`. It expands the
question, retrieves candidates with dense and BM25 search, combines their
rankings, expands related table chunks, reranks the results with a Sentence
Transformers cross-encoder, and sends the selected context to Gemini.
Retrieved source metadata is available in the collapsible **Sources** section.

## Command-line interface

The original terminal workflow remains available:

```powershell
python main.py
```

## Project structure

```text
app.py                  Streamlit chat interface and session state
main.py                 Command-line chat entry point
rag/                    Backend Python package
    __init__.py
    pipeline.py         Shared RAG workflow and response types
    augmentation.py     Search-query augmentation
    retrieval.py        Dense retrieval, BM25, fusion, and table expansion
    reranker.py         Cross-encoder reranking
    ingestion.py        PDF extraction, chunking, embedding, and storage
    config.py           Configuration and lazy model/database clients
    system_prompt.py    Answering and query-augmentation prompts
assets/
    styles.css          Streamlit visual styles
tests/                  Offline tests, optional live checks, and PDF audits
data/                   Source PDFs
chroma_db/              Generated persistent vector database
requirements.txt        Python dependencies
docker-compose.yaml     Local model runtime configuration
```

The UI uses native Streamlit forms and chat-message widgets for interaction;
custom CSS in `assets/styles.css` provides the visual design. The Streamlit UI does
not replace or modify the existing command-line entry point.

## Notes

- Chunk token sizes in `rag/ingestion.py` are estimated from character counts,
  rather than measured with a model tokenizer.
- The answer prompt requests citations. `rag/pipeline.py` supplies numbered
  context markers and source labels derived from retrieved chunks; verify the
  cited passages in the displayed source metadata.

## Tests

Run the following commands from the project root with the virtual environment
active. The tests use Python's built-in unittest, temporary PDF extracts from
the included report, temporary ChromaDB stores, mocked model clients, and
deterministic test vectors. No API key is needed.

Run the complete suite, including the regression checks for table context,
chunk sizing, document isolation and reindexing.

```powershell
python -m unittest -v tests.test_memory tests.test_config tests.test_ingestion tests.ingestion_diagnostics tests.test_retrieval_pipeline tests.test_augmentation tests.test_app
```

To run only the eight original regression checks, use the following command.

```powershell
python -m unittest -v tests.ingestion_diagnostics
```

Run the slower audit to extract all 161 pages and measure chunk sizes,
header repetition and row preservation. It compares HTML data rows before
and after splitting. It cannot detect values omitted during PDF extraction
or verify that every header is semantically complete.

```powershell
python -m tests.audit_report
```
