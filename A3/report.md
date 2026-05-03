# Engineering College Recommender — Project Report

**Course:** Statistical Methods in AI (SMAI) — Assignment 3  
**Institute:** International Institute of Information Technology, Hyderabad (IIITH)  
**Dataset:** NIRF 2025 Engineering Rankings — Official PDF Reports  
**Submission Date:** May 2026

**Team Name:** Token Match

| Name | Roll No. | Email |
|------|----------|-------|
| Sai Pradeep | 2025900013 | saipradeep.p@students.iiit.ac.in |
| Amjad Shaik | 2025900012 | amjad.shaik@students.iiit.ac.in |

**GitHub Repository:**
- HTTPS: https://github.com/1234saipradeep/Engineering_College_Recommender.git
- SSH: `git@github.com:1234saipradeep/Engineering_College_Recommender.git`

---

## 1. Problem Statement and Motivation

Choosing the right engineering college is one of the most consequential decisions in a student's academic journey. India produces hundreds of thousands of engineering graduates each year, and the National Institutional Ranking Framework (NIRF), published annually by the Ministry of Education, Government of India, is the most authoritative public benchmark for comparing institutions.

However, NIRF data is distributed across hundreds of individual PDF reports — one per college — each containing detailed submission data on teaching quality, research output, graduate outcomes, outreach, and faculty strength. Navigating this information manually is tedious, and simple keyword search fails to capture semantic intent.

This project builds a **Retrieval-Augmented Generation (RAG) system** that lets a student have a natural language conversation about engineering colleges. The system:

- Retrieves the most relevant NIRF PDF excerpts for each query using semantic vector search.
- Grounds an LLM's answer exclusively in those retrieved facts, preventing hallucination.
- Maintains conversational context across turns, enabling follow-up questions.
- Presents a clean chat interface with collapsible source attribution per answer.

---

## 2. System Architecture Overview

The pipeline has four distinct layers, each implemented as a separate module:

```
User Query (natural language)
        │
        ▼
┌─────────────────────────┐
│  FAISS Semantic Search  │  ← sentence-transformers/all-MiniLM-L6-v2
│  (embeddings_store.py)  │    cosine similarity over 311 page-chunks
└────────────┬────────────┘
             │  top-k relevant PDF page excerpts
             ▼
┌─────────────────────────┐
│  Grounded LLM Response  │  ← OpenAI gpt-4o-mini
│     (llm_utils.py)      │    context-injected system prompt
└────────────┬────────────┘
             │  markdown-formatted answer
             ▼
┌─────────────────────────┐
│  Streamlit Chat UI      │  ← multi-turn chat with sidebar + source expander
│       (app.py)          │
└─────────────────────────┘
```

**Data flow before serving:**

```
nirfindia.org HTML tables  ──►  nirf_scraper.py  ──►  nirf_rankings.json
                                                           │
103 NIRF PDF reports       ──►  data_processor.py  ────────┤
(Dataset/ folder)               (PyMuPDF + regex)          │
                                                    311 page chunks
                                                           │
                                               embeddings_store.py
                                           (encode + FAISS index build)
                                                           │
                                              faiss_chunks_index.bin
                                              chunks_metadata.pkl
```

---

## 3. Data Collection and Processing

### 3.1 NIRF Website Scraping (`nirf_scraper.py`)

Rather than hardcoding college metadata, the system dynamically fetches authoritative ranking data from the official NIRF website at startup. This ensures correctness and forward-compatibility with future ranking cycles.

**Source URLs scraped:**

| URL | Rank Band |
|-----|-----------|
| `nirfindia.org/Rankings/2025/EngineeringRanking.html` | 1 – 100 |
| `nirfindia.org/Rankings/2025/EngineeringRanking150.html` | 101 – 150 |
| `nirfindia.org/Rankings/2025/EngineeringRanking200.html` | 151 – 200 |
| `nirfindia.org/Rankings/2025/EngineeringRanking300.html` | 201 – 300 |

**HTML parsing strategy (BeautifulSoup + lxml):**

The NIRF ranking pages render a standard HTML `<table>`. Each row encodes one college:

- `td[0]` — IR-ID (e.g., `IR-E-U-0456`)
- `td[1]` — College name (plain text), plus a nested hidden `<table>` containing the five sub-scores: TLR, RPC, GO, OI, Perception
- `td[2]` – `td[5]` — City, State, Total Score, Rank

A key parsing challenge was that `td[1]` contained both the college name and the hidden sub-score table. The parser extracts sub-scores first (before any DOM mutation), then strips all nested tags to isolate the clean name string.

**Fields extracted per college:**

| Field | Description |
|-------|-------------|
| `ir_id` | Unique NIRF institution identifier |
| `name` | Official college name |
| `city` / `state` | Location |
| `total_score` | Composite NIRF score (out of 100) |
| `nirf_rank` | Overall engineering rank |
| `tlr_score` | Teaching, Learning & Resources |
| `rpc_score` | Research & Professional Practice |
| `go_score` | Graduation Outcomes |
| `oi_score` | Outreach & Inclusivity |
| `pr_score` | Perception score |

The result is cached as `nirf_rankings.json`. On subsequent runs, the cache is read directly (no network call). Pass `force_refresh=True` to re-fetch.

### 3.2 PDF Parsing and Chunk Extraction (`data_processor.py`)

Each college in the dataset has an individual NIRF PDF report (e.g., `IR-E-U-0456.pdf`). These PDFs contain detailed tabular submissions across:

- Faculty profile and count
- Publication and citation counts
- PhD student enrolment
- UG/PG placement statistics (salary medians, employer names)
- Sponsored research funding amounts
- Infrastructure and outreach metrics

**PDF text extraction** uses PyMuPDF (`fitz`). Each page is extracted as a plain-text string.

**Boilerplate stripping:** Every NIRF PDF page begins with a standard government header:

```
National Institutional Ranking Framework | Ministry of Education | 
Government of India | Data Submitted by Institution for India Rankings '2025'
```

A compiled regex (`_BOILERPLATE`) strips this from each page before any further processing, ensuring embedding vectors capture college-specific content rather than identical government text.

**Extra metadata mined from PDFs via regex:**

| Field | Extraction Method |
|-------|-------------------|
| `faculty_count` | Regex on "Number of faculty members entered" |
| `median_salary` | Regex on salary number patterns in placement tables |
| `research_funding_cr` | Regex on "Total Amount Received (Amount in Rupees)" |

**Chunk structure:** Each page becomes one chunk dict with fields: `ir_id`, `name`, `nirf_rank`, `city`, `state`, `total_score`, `page_num`, `text`, `embed_text`.

The `embed_text` field prepends a structured identity prefix to the raw page text:

```
[Indian Institute of Technology Madras | NIRF Rank 1 | Chennai, Tamil Nadu]
<page text content>
```

This prefix acts as a semantic anchor — ensuring that embedding-space proximity reflects both topical similarity and institutional identity.

**Scale:** 103 PDF files → 311 page-level chunks (average ~3 pages per PDF, with some 4-page reports).

---

## 4. Embeddings and Vector Index (`embeddings_store.py`)

### 4.1 Embedding Model

**Model:** `sentence-transformers/all-MiniLM-L6-v2`  
**Embedding dimension:** 384  
**Normalisation:** L2-normalised (unit vectors)

This model is a distilled MiniLM transformer fine-tuned on a large corpus of sentence-pair similarity tasks. At 22M parameters it is compact and fast while maintaining strong semantic retrieval performance — well-suited for a document chunk retrieval task where inference must run at query time.

All 311 chunk texts are encoded in a single batch call with `normalize_embeddings=True`, producing a float32 matrix of shape `(311, 384)`.

### 4.2 FAISS Index

**Index type:** `faiss.IndexFlatIP` (exact inner product search)  
**Similarity metric:** Cosine similarity (equivalent to inner product on L2-normalised vectors)

`IndexFlatIP` performs exact brute-force search — appropriate for a corpus of 311 vectors where approximate nearest-neighbour methods would offer no meaningful speedup and would introduce unnecessary approximation error.

**Persistence:** The index is serialised to `faiss_chunks_index.bin` and chunk metadata to `chunks_metadata.pkl`. On subsequent Streamlit restarts, these are loaded from disk in milliseconds via `@st.cache_resource`.

### 4.3 Search with Diversity Cap

The `search_chunks` function implements a **per-college diversity cap** to avoid all top-k results coming from the same multi-page report:

```python
def search_chunks(query, top_k=8, max_per_college=2) -> list[dict]:
    # encode query → L2-normalise → inner product search
    # filter: include chunk only if college not yet at max_per_college count
```

With `max_per_college=2`, a query about "best placements" might return pages from 4–6 different colleges rather than 8 pages from a single top-ranked IIT. This improves the diversity and utility of the LLM context.

---

## 5. Language Model and RAG Pipeline (`llm_utils.py`)

### 5.1 Context Construction

Retrieved chunks are formatted into a structured context block injected into the system prompt. Each chunk renders as:

```
### <College Name>  |  NIRF Rank #<N>  |  <City>, <State>  |  Score: <X>/100  |  (Report page <P>)
<raw page text>
---
```

The total context is capped at **7,000 characters** (`MAX_CONTEXT_CHARS`). If accumulated chunks exceed this limit, the final chunk is truncated and marked with an ellipsis. This prevents context-window overflow while ensuring the LLM always receives structured, labelled excerpts.

### 5.2 System Prompt Design

The system prompt establishes the LLM's role and constrains its behaviour:

```
You are an expert college counsellor helping Indian students choose engineering colleges.
You have been given excerpts from official NIRF reports submitted by colleges to the 
Government of India.

Rules:
- Answer ONLY using facts present in the context below. Do not hallucinate.
- Always cite the college name and specific figures (ranks, scores, salaries, funding).
- Use markdown: bullet points, bold names, tables where appropriate.
- For comparisons, use a table with relevant columns.
- If the context is insufficient to fully answer, say so honestly.
- For follow-up questions, use the conversation history to maintain coherence.
```

Strict grounding instructions ("do not hallucinate", "only use facts present in the context") are essential when the LLM model has broader world knowledge that could bleed into answers — keeping outputs factual and auditable.

### 5.3 Multi-Turn Conversation

The `chat_response` function accepts a `history` list of prior `{role, content}` message dicts. Up to the **last 6 messages** (3 user+assistant exchanges) are prepended before the current query in the OpenAI messages array:

```
[system: context + rules]
[user: prior turn 1]
[assistant: prior answer 1]
[user: prior turn 2]
[assistant: prior answer 2]
[user: current query]
```

This allows natural follow-up questions such as "What about its faculty?" after "Tell me about IIT Bombay" without the user needing to re-specify the college each time.

**Model parameters:**

| Parameter | Value |
|-----------|-------|
| Model | `gpt-4o-mini` |
| `max_tokens` | 800 |
| `temperature` | 0.6 |

### 5.4 Graceful Fallback

`chat_response_safe` wraps the OpenAI call in a try/except. If the API call fails (network error, rate limit, missing key), it returns a plain-text fallback listing the top matching college names with their ranks and scores — so the interface remains functional even without LLM access.

---

## 6. Streamlit Chat Interface (`app.py`)

### 6.1 Layout and Components

The application uses Streamlit's native chat primitives for a polished, messenger-style UI:

- **Main area:** Full-width chat thread using `st.chat_message` with custom avatars (🧑‍🎓 for user, 🎓 for assistant)
- **Chat input bar:** `st.chat_input` at the bottom of the page — standard chat UX
- **Sidebar:** Contains the branding, sample question buttons, a "chunks retrieved" slider, and a conversation reset button

### 6.2 Session State Management

Streamlit rerenders the entire page on each interaction. Two session state keys persist state across reruns:

| Key | Type | Purpose |
|-----|------|---------|
| `messages` | `list[dict]` | Full conversation history (`role` + `content`) |
| `msg_sources` | `dict[int, list]` | Maps each assistant message index to its retrieved chunks |

The `msg_sources` dict enables re-rendering the source expander for past messages when the conversation is scrolled — without re-querying the index.

### 6.3 Source Attribution

After each assistant response, a collapsible `st.expander` shows which NIRF reports were retrieved. For each unique college in the retrieved chunks:

```
College Name
🏆 NIRF #<rank>   📍 City, State
Score: X.XX/100   Match: YY%
```

The match percentage is the cosine similarity score from FAISS, giving users transparency into retrieval confidence.

### 6.4 Sidebar Quick Questions

Eight pre-defined sample questions are rendered as full-width buttons in the sidebar. Clicking one sets a `_pending` key in session state (since Streamlit widget callbacks cannot directly call async pipelines mid-render). On the next rerun, the pending query is consumed and routed through `handle_query`, which:

1. Appends the user message to `messages`
2. Calls `search_chunks(query, top_k=k, max_per_college=2)`
3. Passes chunks + history to `chat_response_safe`
4. Renders the answer and sources in the chat thread
5. Saves the assistant reply and chunk sources to session state

### 6.5 Knowledge Base Loading

The FAISS index and chunk metadata are loaded once per Streamlit server session using `@st.cache_resource`. This decorator caches the return value of `build_chunk_index()` globally — so the model is not reloaded and the index is not re-read on every page interaction.

---

## 7. Technology Stack

| Component | Library / Tool | Version |
|-----------|---------------|---------|
| Web UI | Streamlit | 1.57.0 |
| Embedding model | sentence-transformers | 5.4.1 |
| Embedding backbone | all-MiniLM-L6-v2 | — |
| Vector store | faiss-cpu | 1.13.2 |
| LLM API | openai (gpt-4o-mini) | 2.33.0 |
| PDF parsing | PyMuPDF (fitz) | 1.27.2.3 |
| Web scraping | requests + beautifulsoup4 + lxml | — |
| Environment | python-dotenv | 1.2.2 |
| Runtime | Python | 3.12 |

---

## 8. Key Design Decisions

### Dynamic vs. Hardcoded Metadata
Early versions hardcoded NIRF rankings (50 colleges) as a Python dict. This was replaced with `nirf_scraper.py`, which fetches all 100+ colleges from the live NIRF website and caches to JSON. This decouples the codebase from stale data — updating to NIRF 2026 rankings would require only clearing `nirf_rankings.json`.

### Page-Level Chunking
Chunking at the PDF page boundary (rather than fixed token windows) was chosen because each NIRF report page corresponds to a coherent section (e.g., "Faculty & Infrastructure", "Graduation Outcomes"). This preserves semantic coherence within each chunk, improving retrieval precision.

### Embed-Text Prefixing
Prepending `[College Name | NIRF Rank N | City, State]` to each chunk's embedding text anchors the vector in both topical and identity space. Without this, queries like "Tell me about NIT Rourkela" might retrieve thematically similar pages from wrong colleges.

### Diversity Cap in Retrieval
Without a per-college cap, the top-8 results for a query about a famous institution could all come from that one college's multi-page report. The `max_per_college=2` cap forces the retrieved context to include multiple colleges, producing richer comparative answers.

---

## 9. Sample Outputs

*(Sample conversation screenshots / transcripts to be added here)*

---

## 10. Limitations and Future Work

| Limitation | Potential Improvement |
|------------|-----------------------|
| Only 103 PDFs in the dataset — many ranked colleges missing | Automate PDF download from NIRF website for all ranked colleges |
| Additional ranking pages (101–300) return no data due to NIRF site structure differences | Inspect alternate page structures or use the NIRF API if available |
| Context cap of 7,000 characters may truncate long answers | Use `gpt-4o` (128k context) or implement hierarchical retrieval |
| No explicit re-ranking step | Add a cross-encoder reranker (e.g., `ms-marco-MiniLM-L-6-v2`) after FAISS retrieval |
| PDF regex extraction is fragile for non-standard formats | Train a structured information extraction model on NIRF PDF schema |
| `nirf_rankings.json` cache does not auto-expire | Add TTL-based cache invalidation |

---

## 11. How to Run

```bash
# 1. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\activate          # Windows
# source venv/bin/activate       # Linux/macOS

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set OpenAI API key
echo OPEN_AI_API_KEY=sk-proj-... > .env

# 4. Launch the app
streamlit run app.py
```

On first run, the app will:
1. Fetch NIRF rankings from `nirfindia.org` → `nirf_rankings.json`
2. Parse all PDFs → `chunks_data.json` (311 chunks)
3. Encode chunks and build FAISS index → `faiss_chunks_index.bin`

Subsequent runs load from cache and start in seconds.

**To force a full rebuild** (e.g., after adding new PDFs):

```bash
# Delete cache files
del nirf_rankings.json colleges_data.json chunks_data.json faiss_chunks_index.bin chunks_metadata.pkl

# Relaunch — will rebuild automatically
streamlit run app.py
```
