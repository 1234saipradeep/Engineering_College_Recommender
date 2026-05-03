"""
nirf_scraper.py
Fetches NIRF 2025 Engineering Rankings from the official website and
caches the result locally as nirf_rankings.json.

Source:
  https://www.nirfindia.org/Rankings/2025/EngineeringRanking.html
  (+ rank-band pages for 101-150, 151-200, 201-300)

No hardcoded data — everything is parsed from the live website.
"""

import json
import os
import re

import requests
from bs4 import BeautifulSoup

RANKINGS_CACHE = os.path.join(os.path.dirname(__file__), "nirf_rankings.json")

# All pages that list Engineering rankings
RANKING_URLS = [
    "https://www.nirfindia.org/Rankings/2025/EngineeringRanking.html",      # 1-100
    "https://www.nirfindia.org/Rankings/2025/EngineeringRanking150.html",   # 101-150
    "https://www.nirfindia.org/Rankings/2025/EngineeringRanking200.html",   # 151-200
    "https://www.nirfindia.org/Rankings/2025/EngineeringRanking300.html",   # 201-300
]

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36"
    )
}


def _parse_page(html: str) -> list[dict]:
    """Parse one NIRF ranking HTML page into a list of college records."""
    soup = BeautifulSoup(html, "lxml")
    records: list[dict] = []

    # Find the main ranking table (class contains 'table')
    table = soup.find("table", class_=re.compile(r"table"))
    if table is None:
        return records

    for row in table.find("tbody").find_all("tr"):
        cells = row.find_all("td", recursive=False)
        if len(cells) < 6:
            continue

        ir_id = cells[0].get_text(strip=True)
        if not re.match(r"^IR-E-", ir_id):
            continue

        name_cell = cells[1]

        # ── Sub-scores (TLR, RPC, GO, OI, Perception) ────────────────────────
        # These live inside a hidden <table> inside cells[1] — extract FIRST
        # before we decompose the divs for name extraction.
        tlr = rpc = go = oi = perception = None
        sub_table = name_cell.find("table")
        if sub_table:
            sub_cells = sub_table.find_all("td")
            if len(sub_cells) >= 5:
                try:
                    tlr        = float(sub_cells[0].get_text(strip=True))
                    rpc        = float(sub_cells[1].get_text(strip=True))
                    go         = float(sub_cells[2].get_text(strip=True))
                    oi         = float(sub_cells[3].get_text(strip=True))
                    perception = float(sub_cells[4].get_text(strip=True))
                except (ValueError, IndexError):
                    pass

        # ── College name ──────────────────────────────────────────────────────
        # Remove all nested divs/tables so we get only the plain text name
        for tag in name_cell.find_all(["div", "table"]):
            tag.decompose()
        name = name_cell.get_text(strip=True)
        name = re.sub(r"\s*More Details.*$", "", name, flags=re.IGNORECASE).strip()

        city        = cells[2].get_text(strip=True) if len(cells) > 2 else ""
        state       = cells[3].get_text(strip=True) if len(cells) > 3 else ""
        total_score = None
        nirf_rank   = None
        try:
            total_score = float(cells[4].get_text(strip=True))
        except (ValueError, IndexError):
            pass
        try:
            nirf_rank = int(cells[5].get_text(strip=True))
        except (ValueError, IndexError):
            pass

        records.append({
            "ir_id":       ir_id,
            "name":        name,
            "city":        city,
            "state":       state,
            "total_score": total_score,
            "nirf_rank":   nirf_rank,
            "tlr_score":   tlr,
            "rpc_score":   rpc,
            "go_score":    go,
            "oi_score":    oi,
            "pr_score":    perception,
        })

    return records


def fetch_nirf_rankings(force_refresh: bool = False) -> dict[str, dict]:
    """
    Return a dict mapping IR-ID → college info dict.
    Data is fetched from the NIRF website on first call and cached locally.

    Args:
        force_refresh: If True, ignore the cache and re-fetch from the website.

    Returns:
        {
          "IR-E-U-0456": {
              "ir_id": "IR-E-U-0456",
              "name": "Indian Institute of Technology Madras",
              "city": "Chennai",
              "state": "Tamil Nadu",
              "total_score": 88.72,
              "nirf_rank": 1,
              "tlr_score": 95.70,
              "rpc_score": 90.74,
              "go_score": 82.29,
              "oi_score": 63.25,
              "pr_score": 100.0,
          },
          ...
        }
    """
    if not force_refresh and os.path.exists(RANKINGS_CACHE):
        with open(RANKINGS_CACHE, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if cached:
            return cached

    all_records: dict[str, dict] = {}
    for url in RANKING_URLS:
        try:
            print(f"  Fetching {url} …")
            response = requests.get(url, headers=_HEADERS, timeout=20)
            response.raise_for_status()
            records = _parse_page(response.text)
            for rec in records:
                all_records[rec["ir_id"]] = rec
            print(f"    → {len(records)} colleges parsed")
        except Exception as exc:
            print(f"    ✗ Failed ({exc})")
            continue

    if all_records:
        with open(RANKINGS_CACHE, "w", encoding="utf-8") as f:
            json.dump(all_records, f, ensure_ascii=False, indent=2)
        print(f"\nCached {len(all_records)} colleges to nirf_rankings.json")
    else:
        print("\n⚠  No data fetched — check network or site structure.")

    return all_records


if __name__ == "__main__":
    rankings = fetch_nirf_rankings(force_refresh=True)
    print(f"\nTotal colleges fetched: {len(rankings)}")
    for ir_id, info in list(rankings.items())[:3]:
        print(json.dumps(info, indent=2))
