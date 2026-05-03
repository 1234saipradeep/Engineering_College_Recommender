"""
data_processor.py
Extracts and parses structured college information from NIRF PDF reports.
Saves the processed data to colleges_data.json for caching.

College names, ranks, scores, city and state come from the authoritative
NIRF 2025 Engineering Rankings table (nirfindia.org). The PDFs are mined
for extra context (placement, faculty, research funding) used to enrich
the embedding descriptions.
"""

import os
import re
import json
import fitz  # PyMuPDF

from nirf_scraper import fetch_nirf_rankings


DATASET_DIR = os.path.join(os.path.dirname(__file__), "Dataset")
OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "colleges_data.json")


# ── NIRF 2025 Engineering Rankings (fetched dynamically from nirfindia.org) ──
# Keyed by IR-ID → {name, city, state, total_score, nirf_rank, …}
NIRF_RANKINGS: dict[str, dict] = fetch_nirf_rankings()


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract full text from a PDF file."""
    text = []
    with fitz.open(pdf_path) as doc:
        for page in doc:
            text.append(page.get_text())
    return "\n".join(text)


def _extract_pdf_name(text: str) -> str:
    """
    Extract the institute name from the PDF text.
    NIRF PDFs have a line: 'Institute Name: <name> [IR-E-...]'
    """
    m = re.search(r"Institute\s+Name\s*:\s*(.+?)\s*\[IR-E-", text)
    if m:
        return m.group(1).strip()
    return ""


def _extract_pdf_extras(text: str) -> dict:
    """
    Mine the PDF submission data for extra context used in the embedding
    description: placement median salary, faculty count, research funding.
    """
    extras = {
        "median_salary": None,
        "faculty_count": None,
        "research_funding_cr": None,
    }

    # Faculty count
    m = re.search(r"Number of faculty members entered\s*[\n\r]+\s*(\d+)", text)
    if m:
        extras["faculty_count"] = int(m.group(1))

    # Median salary (UG placement) – amounts are written as plain numbers followed
    # by a parenthesised description, e.g. "1896000(Eighteen Lakhs…)"
    salary_matches = re.findall(r"(\d{5,9})\([A-Z]", text)
    if salary_matches:
        salaries = [int(s) for s in salary_matches if 100000 <= int(s) <= 50000000]
        if salaries:
            extras["median_salary"] = max(salaries)  # take the highest reported value

    # Total sponsored research funding (most recent year)
    m = re.search(
        r"Total Amount Received \(Amount in Rupees\)\s*[\n\r]+\s*(\d+)\s*[\n\r]+\s*\d+",
        text,
    )
    if m:
        rupees = int(m.group(1))
        extras["research_funding_cr"] = round(rupees / 1e7, 1)  # convert to crores

    return extras


def parse_college_data(text: str, filename: str) -> dict:
    """
    Build a college profile combining:
    - Authoritative NIRF 2025 data (name, rank, score, city, state)
    - Extra context mined from the PDF (placements, faculty, research)
    """
    ir_id = os.path.splitext(filename)[0]
    nirf = NIRF_RANKINGS.get(ir_id, {})

    # Name: prefer NIRF lookup, fall back to PDF "Institute Name:" line
    name = nirf.get("name") or _extract_pdf_name(text) or ir_id

    extras = _extract_pdf_extras(text)

    college: dict = {
        "ir_id": ir_id,
        "name": name,
        "city": nirf.get("city", ""),
        "state": nirf.get("state", ""),
        "nirf_rank": nirf.get("nirf_rank"),
        "total_score": nirf.get("total_score"),
        "type": "Engineering",
        "faculty_count": extras["faculty_count"],
        "median_salary_lpa": (
            round(extras["median_salary"] / 100000, 1)
            if extras["median_salary"]
            else None
        ),
        "research_funding_cr": extras["research_funding_cr"],
        "description": "",
    }

    # ── Build free-text description for embedding ─────────────────────────────
    parts = [name, "engineering college"]
    city, state = college["city"], college["state"]
    if city:
        parts.append(f"located in {city}")
    if state:
        parts.append(state)
    if college["nirf_rank"]:
        parts.append(f"NIRF engineering rank {college['nirf_rank']}")
    if college["total_score"]:
        parts.append(f"NIRF score {college['total_score']:.2f}")
    if college["faculty_count"]:
        parts.append(f"{college['faculty_count']} faculty members")
    if college["median_salary_lpa"]:
        parts.append(f"median placement salary {college['median_salary_lpa']} LPA")
    if college["research_funding_cr"]:
        parts.append(f"research funding {college['research_funding_cr']} crore rupees")

    college["description"] = ", ".join(parts) + "."
    return college


def load_or_build_colleges(force_rebuild: bool = False) -> list[dict]:
    """
    Load college data from cache (colleges_data.json) if it exists,
    otherwise parse all PDFs and save the result.
    """
    if not force_rebuild and os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            return json.load(f)

    colleges = []
    pdf_files = [f for f in os.listdir(DATASET_DIR) if f.lower().endswith(".pdf")]
    print(f"Parsing {len(pdf_files)} PDF files…")

    for pdf_file in sorted(pdf_files):
        pdf_path = os.path.join(DATASET_DIR, pdf_file)
        try:
            text = extract_text_from_pdf(pdf_path)
            college = parse_college_data(text, pdf_file)
            colleges.append(college)
            print(f"  ✓ {pdf_file}  →  {college['name'] or '(unnamed)'}")
        except Exception as e:
            print(f"  ✗ {pdf_file}: {e}")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(colleges, f, ensure_ascii=False, indent=2)

    print(f"\nSaved {len(colleges)} colleges to {OUTPUT_FILE}")
    return colleges


# ─────────────────────────────────────────────────────────────────────────────
# Chunk extraction – used by the RAG pipeline
# Each PDF page becomes one chunk, annotated with college metadata.
# ─────────────────────────────────────────────────────────────────────────────

CHUNKS_FILE = os.path.join(os.path.dirname(__file__), "chunks_data.json")

_BOILERPLATE = re.compile(
    r"(National Institutional Ranking Framework|Ministry of Education"
    r"|Government of India|Data Submitted by Institution for India Rankings '2025')\s*",
    re.IGNORECASE,
)


def _clean_chunk_text(text: str) -> str:
    """Strip NIRF header boilerplate that appears on every page."""
    return _BOILERPLATE.sub("", text).strip()


def extract_chunks_from_pdf(pdf_path: str, ir_id: str) -> list[dict]:
    """
    Extract page-level text chunks from a PDF.
    Each chunk is enriched with NIRF metadata and an 'embed_text' field
    that prefixes college identity for better embedding quality.
    """
    nirf = NIRF_RANKINGS.get(ir_id, {})
    name = nirf.get("name", ir_id)
    rank = nirf.get("nirf_rank", "?")
    city = nirf.get("city", "")
    state = nirf.get("state", "")

    chunks = []
    with fitz.open(pdf_path) as doc:
        for page_num, page in enumerate(doc):
            raw = page.get_text().strip()
            text = _clean_chunk_text(raw)
            if len(text) < 80:
                continue
            embed_text = (
                f"[{name} | NIRF Rank {rank} | {city}, {state}]\n{text}"
            )
            chunks.append({
                "ir_id": ir_id,
                "name": name,
                "nirf_rank": nirf.get("nirf_rank"),
                "city": city,
                "state": state,
                "total_score": nirf.get("total_score"),
                "page_num": page_num + 1,
                "text": text,
                "embed_text": embed_text,
            })
    return chunks


def load_or_build_chunks(force_rebuild: bool = False) -> list[dict]:
    """
    Load or build page-level text chunks from all PDFs.
    Cached to chunks_data.json.
    """
    if not force_rebuild and os.path.exists(CHUNKS_FILE):
        with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)

    all_chunks: list[dict] = []
    pdf_files = [f for f in os.listdir(DATASET_DIR) if f.lower().endswith(".pdf")]
    print(f"Chunking {len(pdf_files)} PDFs…")
    for pdf_file in sorted(pdf_files):
        ir_id = os.path.splitext(pdf_file)[0]
        pdf_path = os.path.join(DATASET_DIR, pdf_file)
        try:
            chunks = extract_chunks_from_pdf(pdf_path, ir_id)
            all_chunks.extend(chunks)
            print(f"  ✓ {pdf_file}  →  {len(chunks)} chunks")
        except Exception as exc:
            print(f"  ✗ {pdf_file}: {exc}")

    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)
    print(f"\nTotal chunks: {len(all_chunks)}")
    return all_chunks


if __name__ == "__main__":
    colleges = load_or_build_colleges(force_rebuild=True)
    print(f"\nTotal colleges parsed: {len(colleges)}")
    for c in colleges[:3]:
        print(json.dumps(c, indent=2))
    chunks = load_or_build_chunks(force_rebuild=True)
    print(f"\nSample chunk:\n{json.dumps(chunks[0], indent=2)}")
