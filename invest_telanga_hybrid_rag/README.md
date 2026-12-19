# Hybrid RAG Assistant — Invest Telangana Global Summit 2026

A beginner-friendly Retrieval-Augmented Generation (RAG) project built around the supplied three-page summit report.

## Features
1. PDF text extraction with page metadata.
2. Fixed-size character chunking with configurable overlap.
3. Semantic retrieval using `sentence-transformers/all-MiniLM-L6-v2`.
4. Keyword retrieval using BM25.
5. Reciprocal Rank Fusion (RRF) to combine both rankings.
6. Streamlit chat interface with retrieved source passages and page references.
7. Optional Gemini answer generation. Without a Gemini API key, the app displays the relevant retrieved passages.

## Project structure

```text
invest_telanga_hybrid_rag/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── data/
│   └── Invest Telangana Global Summit 2026 Report.pdf
└── src/
    ├── __init__.py
    ├── ingestion.py
    ├── retrieval.py
    └── answer.py
```

## Setup (Windows PowerShell)

Open PowerShell in this project folder and run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this once in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Optional Gemini setup

Copy `.env.example` to `.env`, then add your Gemini API key:

```text
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```

Do not upload `.env` or expose your API key on GitHub.

## Run the application

```powershell
streamlit run app.py
```

Streamlit will display a local URL, normally `http://localhost:8501`.

The first run downloads the sentence-transformer embedding model. Internet access is needed for this initial download.

## Pipeline explanation

### 1. Ingestion
`src/ingestion.py` extracts text page by page using PyPDF. It then splits each page into fixed character windows (default 1,000 characters) with 150 characters of overlap. Page number and chunk ID are retained as metadata.

### 2. Hybrid retrieval
`src/retrieval.py` runs two retrieval methods:
- Semantic: embeds the query and document chunks, then ranks chunks by cosine similarity.
- Keyword: BM25 ranks chunks based on query-term matches.

Reciprocal Rank Fusion (RRF) combines the two rankings. The default weights are 0.5 and 0.5. This helps retrieve both conceptually similar passages and passages containing exact terms.

### 3. Answer generation
`src/answer.py` sends the question and retrieved passages to Gemini when `GEMINI_API_KEY` is configured. The prompt instructs the model to answer only from retrieved context and cite page numbers. Without a key, retrieved passages are shown directly.

## Example questions
- How much investment was committed at the summit?
- Which sector received the highest investment commitment?
- What are the CURE, PURE and RARE zones?
- How many jobs are expected from the automobile and EV sector?
- What is the Telangana–Texas Startup Corridor?

## Notes
- This is a compact demonstration project, not a production deployment.
- The index is rebuilt when the app starts or when chunking settings change.
- The source PDF is the only knowledge source. Answers should not be treated as independent verification of the report's claims.
