# Engineering College Recommender

**Team Name:** Token Match  
**Members:** Sai Pradeep (2025900013) · Amjad Shaik (2025900012)  
**Course:** SMAI – Assignment 3 · IIIT Hyderabad

**GitHub Repository:**
- HTTPS: https://github.com/1234saipradeep/Engineering_College_Recommender.git
- SSH: `git@github.com:1234saipradeep/Engineering_College_Recommender.git`

---

## Overview

A Streamlit-based recommendation system for Indian engineering colleges using the NIRF dataset.  
Type a free-text query (or pick a quick-filter chip) and get a ranked list of colleges with NIRF score breakdowns and an AI-generated "Why this college?" explanation.

**Tech stack:**
- `sentence-transformers/all-MiniLM-L6-v2` – semantic embeddings
- `faiss-cpu` – cosine similarity retrieval
- `OpenAI gpt-4o-mini` – LLM justification generation
- `PyMuPDF (fitz)` – PDF parsing
- `Streamlit` – web UI

---

## Project Structure

```
A3/
├── Dataset/                  # NIRF PDF files (50 colleges)
├── venv/                     # Python virtual environment
├── app.py                    # Streamlit application (main entry point)
├── data_processor.py         # PDF parsing → colleges_data.json
├── embeddings_store.py       # FAISS index builder + search()
├── llm_utils.py              # OpenAI justification generation
├── requirements.txt          # Python dependencies
├── .env                      # API key (OPEN_AI_API_KEY)
└── project_details.lua       # Project metadata
```

Generated at runtime (cached):
- `colleges_data.json` – parsed college profiles
- `faiss_index.bin` – FAISS vector index
- `colleges_metadata.pkl` – serialised college metadata

---

## Setup

### Prerequisites
- Python 3.10+
- The `.env` file must contain your OpenAI API key:
  ```
  OPEN_AI_API_KEY=sk-...
  ```
  > **Important:** The `.env` file included in this repository contains a placeholder/expired key. You **must** replace the value of `OPEN_AI_API_KEY` with your own valid OpenAI API key before running the app. Without a valid key, LLM justification generation will fail.

### 1. Create and activate the virtual environment

```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running the App

```bash
# Make sure the venv is activated first
.\venv\Scripts\activate       # Windows
source venv/bin/activate      # macOS / Linux

streamlit run app.py
```

Open the URL printed in the terminal (default: `http://localhost:8501`).

> **First launch** will parse all 50 PDFs and build the FAISS index — this takes ~30–60 seconds.  
> Subsequent launches are instant because the index is cached.

---

## How It Works

1. **PDF Parsing** (`data_processor.py`)  
   Each NIRF PDF is parsed with PyMuPDF to extract college name, location, NIRF rank, and score components (TLR, RPC, GO, OI, PR). Results are cached in `colleges_data.json`.

2. **Embedding & Indexing** (`embeddings_store.py`)  
   College descriptions are encoded with `all-MiniLM-L6-v2` and stored in a FAISS `IndexFlatIP` (inner-product on L2-normalised vectors = cosine similarity). The index is saved to `faiss_index.bin`.

3. **Retrieval** (`embeddings_store.py → search()`)  
   The user query is encoded with the same model, and the top-k nearest colleges are retrieved from the FAISS index.

4. **LLM Justification** (`llm_utils.py`)  
   For each result, clicking "Why this college?" sends the query + college profile to OpenAI and streams back a 2–4 sentence explanation tailored to the student's query.

5. **UI** (`app.py`)  
   Streamlit renders a ranked card list with NIRF score bars, quick-filter chips, a Favourites sidebar, and the "Why?" explainer per card.

---

## Rebuilding the Index

If you add or update PDFs in the `Dataset/` folder, delete the cached files and restart:

```bash
del colleges_data.json faiss_index.bin colleges_metadata.pkl   # Windows
# or
rm colleges_data.json faiss_index.bin colleges_metadata.pkl    # macOS/Linux
```

Then run the app again — it will rebuild automatically.

You can also rebuild via CLI:

```bash
.\venv\Scripts\python data_processor.py        # re-parse PDFs
.\venv\Scripts\python embeddings_store.py      # rebuild FAISS index
```
