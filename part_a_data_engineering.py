# ============================================================
# PART A: DATA ENGINEERING & PREPARATION
# RAG System for Academic City Chatbot
# Author: HENRY-LLOYD ANKORA | Index: 10211100382
# ============================================================

import os
import re
import json
import logging
import hashlib
import unicodedata
from datetime import datetime
from pathlib import Path

import pandas as pd

# PDF parsing — install with: pip install pdfplumber
try:
    import pdfplumber
except ImportError:
    print("[WARNING] pdfplumber not installed. Run: pip install pdfplumber")

# ── Logging setup ────────────────────────────────────────────
import sys
_file_handler    = logging.FileHandler("logs/part_a.log", mode="w", encoding="utf-8")
_console_handler = logging.StreamHandler(sys.stdout)
_console_handler.setLevel(logging.INFO)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[_file_handler, _console_handler],
)
log = logging.getLogger(__name__)

# ── Paths (edit these to match your file locations) ──────────
CSV_PATH  = "data/Ghana_Election_Result.csv"
PDF_PATH  = "data/2025-Budget-Statement-and-Economic-Policy_v4.pdf"
OUT_DIR   = Path("chunks")
OUT_DIR.mkdir(exist_ok=True)

# ── Chunking hyper-parameters (justified below) ──────────────
PDF_CHUNK_TOKENS   = 512
PDF_OVERLAP_TOKENS = 64
CSV_CHUNK_ROWS     = 20
CSV_OVERLAP_ROWS   = 3


# ============================================================
# SECTION 1 — CSV CLEANING & CHUNKING
# ============================================================

def clean_csv(path: str) -> pd.DataFrame:
    """Load and clean the Ghana Election Results CSV."""
    log.info("CSV: Loading %s", path)
    df = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")

    original_shape = df.shape
    log.info("   Raw shape: %s rows x %s cols", *original_shape)

    # 1. Normalise column names
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(r"[\s/\-]+", "_", regex=True)
        .str.replace(r"[^\w]", "", regex=True)
    )
    log.info("   Normalised columns: %s", list(df.columns))

    # 2. Drop fully empty rows and columns
    df.dropna(how="all", inplace=True)
    df.dropna(axis=1, how="all", inplace=True)

    # Fix duplicate column names by making them unique
    cols = list(df.columns)
    seen = {}
    new_cols = []
    for c in cols:
        if c in seen:
            seen[c] += 1
            new_cols.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 0
            new_cols.append(c)
    df.columns = new_cols
    log.info("   Deduplicated columns: %s", list(df.columns))

    # 3. Strip whitespace from string columns only
    str_cols = [c for c in df.columns if df[c].dtype == object]
    for col in str_cols:
        df[col] = df[col].astype(str).str.strip()

    # 4. Deduplicate rows
    before = len(df)
    df.drop_duplicates(inplace=True)
    log.info("   Removed %d duplicate rows", before - len(df))

    # 5. Coerce numeric vote columns (replace commas, cast)
    numeric_candidates = [c for c in df.columns
                          if any(k in c for k in ["votes", "valid", "rejected", "total", "percent"])]
    for col in numeric_candidates:
        df[col] = (
            df[col]
            .astype(str)
            .str.replace(",", "", regex=False)
            .str.replace("%", "", regex=False)
            .str.strip()
        )
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 6. Fill remaining NaN strings with empty string
    for col in str_cols:
        df[col] = df[col].fillna("")

    log.info("   Clean shape: %s rows x %s cols", len(df), len(df.columns))
    df.to_csv("data/Ghana_Election_Result_CLEAN.csv", index=False)
    log.info("   Saved cleaned CSV -> data/Ghana_Election_Result_CLEAN.csv")
    return df


def csv_row_to_text(row: pd.Series) -> str:
    """Convert a DataFrame row to a human-readable text passage."""
    parts = []
    for col, val in row.items():
        if pd.notna(val) and str(val).strip():
            label = col.replace("_", " ").title()
            parts.append(f"{label}: {val}")
    return " | ".join(parts)


def chunk_csv(df: pd.DataFrame,
              chunk_rows: int = CSV_CHUNK_ROWS,
              overlap_rows: int = CSV_OVERLAP_ROWS) -> list[dict]:
    """
    Slide a window of `chunk_rows` rows over the DataFrame
    with `overlap_rows` rows of overlap between adjacent chunks.
    Each chunk is serialised to a natural-language text block
    so the embedding model can work on it uniformly.
    """
    chunks = []
    step   = chunk_rows - overlap_rows
    total  = len(df)
    idx    = 0
    chunk_id = 0

    while idx < total:
        window = df.iloc[idx : idx + chunk_rows]
        text   = "\n".join(csv_row_to_text(row) for _, row in window.iterrows())

        chunk = {
            "chunk_id"   : f"csv_{chunk_id:04d}",
            "source"     : "Ghana_Election_Result.csv",
            "type"       : "csv",
            "row_start"  : int(idx),
            "row_end"    : int(min(idx + chunk_rows - 1, total - 1)),
            "num_rows"   : len(window),
            "text"       : text,
            "char_len"   : len(text),
            "approx_tokens": len(text.split()),   # word-level proxy
            "chunk_hash" : hashlib.md5(text.encode()).hexdigest(),
        }
        chunks.append(chunk)
        chunk_id += 1
        idx      += step

    log.info("   CSV → %d chunks  (window=%d rows, overlap=%d rows)",
             len(chunks), chunk_rows, overlap_rows)
    return chunks


# ============================================================
# SECTION 2 — PDF CLEANING & CHUNKING
# ============================================================

def extract_pdf_text(path: str) -> list[dict]:
    """Extract text page-by-page from a PDF using pdfplumber."""
    log.info("── PDF: Extracting text from %s", path)
    pages = []
    with pdfplumber.open(path) as pdf:
        total_pages = len(pdf.pages)
        log.info("   Total pages: %d", total_pages)
        for i, page in enumerate(pdf.pages):
            raw = page.extract_text() or ""
            pages.append({"page": i + 1, "text": raw})
    return pages


def clean_pdf_text(raw: str) -> str:
    """Apply a cascade of text-cleaning rules to extracted PDF text."""
    # Normalise unicode (e.g. ligatures, non-breaking spaces)
    text = unicodedata.normalize("NFKC", raw)

    # Remove page headers / footers (common patterns in budget docs)
    text = re.sub(r"(?m)^Ministry of Finance.*$", "", text)
    text = re.sub(r"(?m)^Government of Ghana.*$", "", text)
    text = re.sub(r"(?m)^\s*\d{1,3}\s*$", "", text)       # lone page numbers
    text = re.sub(r"(?m)^-\s*\d+\s*-$", "", text)          # " - 12 - " style

    # Collapse repeated whitespace / blank lines
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove non-printable control characters (keep newlines)
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r"[^\x20-\x7E\n]", "", text)

    return text.strip()


def tokenise(text: str) -> list[str]:
    """Whitespace tokeniser — sufficient for chunk-size bookkeeping."""
    return text.split()


def chunk_pdf(pages: list[dict],
              chunk_tokens: int  = PDF_CHUNK_TOKENS,
              overlap_tokens: int = PDF_OVERLAP_TOKENS) -> list[dict]:
    """
    Sliding-window token chunker for PDF text.

    Strategy:
      1. Concatenate all page text into one token stream, tagging
         each token with its source page number.
      2. Slide a window of `chunk_tokens` tokens with
         `overlap_tokens` overlap.
      3. Reconstruct the text from the token window and record
         which pages contributed.

    The token-level approach (vs character-level) keeps chunk
    boundaries aligned with word boundaries, which produces
    cleaner embeddings.
    """
    # Build a flat list of (token, page_number) tuples
    tagged_tokens: list[tuple[str, int]] = []
    for p in pages:
        clean = clean_pdf_text(p["text"])
        toks  = tokenise(clean)
        tagged_tokens.extend((t, p["page"]) for t in toks)

    total  = len(tagged_tokens)
    step   = chunk_tokens - overlap_tokens
    chunks = []
    idx    = 0
    chunk_id = 0

    log.info("   PDF token stream length: %d tokens", total)

    while idx < total:
        window  = tagged_tokens[idx : idx + chunk_tokens]
        tokens  = [t for t, _ in window]
        pages_s = sorted({pg for _, pg in window})
        text    = " ".join(tokens)

        chunk = {
            "chunk_id"    : f"pdf_{chunk_id:04d}",
            "source"      : "2025-Budget-Statement.pdf",
            "type"        : "pdf",
            "token_start" : idx,
            "token_end"   : idx + len(window) - 1,
            "pages"       : pages_s,
            "num_tokens"  : len(tokens),
            "text"        : text,
            "char_len"    : len(text),
            "chunk_hash"  : hashlib.md5(text.encode()).hexdigest(),
        }
        chunks.append(chunk)
        chunk_id += 1
        idx      += step

    log.info("   PDF → %d chunks  (window=%d tokens, overlap=%d tokens)",
             len(chunks), chunk_tokens, overlap_tokens)
    return chunks


# ============================================================
# SECTION 3 — COMPARATIVE ANALYSIS  (multiple chunk sizes)
# ============================================================

def comparative_analysis(pages: list[dict], df_csv: pd.DataFrame) -> dict:
    """
    Run chunking at three different window sizes and record
    statistics that proxy for retrieval quality:

    Metrics:
      - num_chunks     : more chunks = finer granularity
      - avg_tokens     : should cluster near target size
      - std_tokens     : lower variance = more uniform chunks
      - overlap_ratio  : actual overlap / chunk size
      - coverage       : total tokens in all chunks / corpus tokens
                         (>1.0 because of overlap, sanity check)
    """
    log.info("── Comparative analysis across chunk configurations")

    all_text = " ".join(clean_pdf_text(p["text"]) for p in pages)
    corpus_tokens = len(tokenise(all_text))

    configs = [
        {"name": "Small  (256 tok / 32 ov)",  "size": 256, "overlap": 32},
        {"name": "Medium (512 tok / 64 ov)",  "size": 512, "overlap": 64},   # ← chosen
        {"name": "Large  (1024 tok / 128 ov)","size":1024, "overlap":128},
    ]

    results = {}
    for cfg in configs:
        chunks = chunk_pdf(pages, cfg["size"], cfg["overlap"])
        token_lens = [c["num_tokens"] for c in chunks]
        avg = sum(token_lens) / len(token_lens) if token_lens else 0
        variance = sum((x - avg) ** 2 for x in token_lens) / len(token_lens) if token_lens else 0
        std = variance ** 0.5
        total_covered = sum(token_lens)

        results[cfg["name"]] = {
            "num_chunks"   : len(chunks),
            "avg_tokens"   : round(avg, 1),
            "std_tokens"   : round(std, 1),
            "overlap_ratio": round(cfg["overlap"] / cfg["size"], 3),
            "coverage"     : round(total_covered / corpus_tokens, 3),
        }
        log.info("   %-32s  chunks=%4d  avg=%.0f  std=%.0f  cov=%.2f",
                 cfg["name"], len(chunks), avg, std, total_covered / corpus_tokens)

    # CSV comparison
    for row_cfg in [(10, 2), (20, 3), (40, 5)]:
        size, overlap = row_cfg
        chunks = chunk_csv(df_csv, size, overlap)
        name   = f"CSV {size:2d} rows / {overlap} ov"
        avg_tok = sum(c["approx_tokens"] for c in chunks) / len(chunks)
        results[name] = {
            "num_chunks"   : len(chunks),
            "avg_tokens"   : round(avg_tok, 1),
            "overlap_ratio": round(overlap / size, 3),
        }

    return results


# ============================================================
# SECTION 4 — SAVE CHUNKS
# ============================================================

def save_chunks(chunks: list[dict], filename: str) -> None:
    path = OUT_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)
    log.info("   Saved %d chunks → %s", len(chunks), path)


# ============================================================
# MAIN
# ============================================================

def main():
    log.info("=" * 60)
    log.info("PART A — DATA ENGINEERING & PREPARATION")
    log.info("Started: %s", datetime.now().isoformat())
    log.info("=" * 60)

    # ── CSV pipeline ──────────────────────────────────────────
    df_clean = clean_csv(CSV_PATH)
    csv_chunks = chunk_csv(df_clean)
    save_chunks(csv_chunks, "csv_chunks.json")

    # ── PDF pipeline ──────────────────────────────────────────
    pages = extract_pdf_text(PDF_PATH)
    pdf_chunks = chunk_pdf(pages)
    save_chunks(pdf_chunks, "pdf_chunks.json")

    # ── Comparative analysis ──────────────────────────────────
    analysis = comparative_analysis(pages, df_clean)

    log.info("\n── COMPARATIVE ANALYSIS RESULTS ──")
    log.info("%-34s  %s  %s  %s  %s",
             "Config", "Chunks", "Avg tok", "Std tok", "Coverage")
    log.info("-" * 75)
    for name, stats in analysis.items():
        log.info("%-34s  %6d  %7.1f  %7s  %s",
                 name,
                 stats["num_chunks"],
                 stats["avg_tokens"],
                 stats.get("std_tokens", "N/A"),
                 stats.get("coverage", "N/A"))

    # Save analysis to JSON for documentation
    with open("logs/chunking_analysis.json", "w") as f:
        json.dump(analysis, f, indent=2)
    log.info("\nAnalysis saved → logs/chunking_analysis.json")

    # ── Summary ───────────────────────────────────────────────
    total_chunks = len(csv_chunks) + len(pdf_chunks)
    log.info("\n── SUMMARY ──")
    log.info("CSV chunks : %d", len(csv_chunks))
    log.info("PDF chunks : %d", len(pdf_chunks))
    log.info("Total      : %d chunks ready for embedding", total_chunks)
    log.info("Done: %s", datetime.now().isoformat())

    return csv_chunks, pdf_chunks, analysis


if __name__ == "__main__":
    main()
