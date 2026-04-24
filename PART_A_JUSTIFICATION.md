# ============================================================
# PART A — DESIGN DECISIONS & JUSTIFICATION
# Ghana Elections Chatbot
# Author: HENRY-LLOYD ANKORA | Index: 10211100382
# ============================================================

## 1. DATA CLEANING DECISIONS

### CSV (Ghana Election Results)
| Step | What was done | Why |
|---|---|---|
| Column normalisation | Lowercase, underscores, strip spaces | Consistent key access in code |
| Drop empty rows/cols | `dropna(how="all")` | Remove blank filler rows from CSV exports |
| Deduplication | `drop_duplicates()` | Prevent repeated rows skewing retrieval |
| Numeric coercion | Strip commas and %, cast to float | Vote counts stored as "1,234" strings need to be numeric |
| NaN fill | Empty string for text cols | Avoid "None" appearing in generated text |

### PDF (2025 Budget Statement)
| Step | What was done | Why |
|---|---|---|
| Unicode normalisation | `unicodedata.normalize("NFKC")` | PDF extraction produces ligatures (ﬁ→fi), curly quotes, non-breaking spaces |
| Header/footer removal | Regex strip of "Ministry of Finance…", lone page numbers | Repeated boilerplate contaminates embeddings |
| Whitespace collapse | Collapse 2+ spaces/3+ newlines | pdfplumber often produces ragged whitespace between columns |
| Control chars removed | Strip non-printable ASCII | PDF artefacts (form feeds, null bytes) corrupt tokenisation |

---

## 2. CHUNKING STRATEGY DESIGN

### 2a. PDF — Sliding Token Window

**Chosen configuration: 512 tokens, 64-token overlap**

#### Justification

The 2025 Budget Statement is a formal policy document. Its structure is:
- Chapters (e.g. "Fiscal Framework", "Revenue Measures")
- Sub-sections (policy rationale, numeric targets, tables)
- Dense paragraphs — typically 80–200 words each

A chunk must:
1. Contain **enough context** that the LLM can answer a policy question without needing adjacent chunks.
2. Be **small enough** that a Top-k=5 retrieval does not exceed the LLM context window.
3. Preserve **cross-boundary continuity** for sentences split across arbitrary token boundaries.

| Parameter | Value | Reasoning |
|---|---|---|
| Chunk size | 512 tokens | ≈ 384 words ≈ 2–3 dense paragraphs. Fits one complete policy argument. |
| Overlap | 64 tokens | 12.5% overlap. Prevents a key sentence split at the boundary from being missed. |
| Granularity choice | Token-level | Word boundaries preserved; character-level splits mid-word. |

**Why not smaller (256)?**
Budget statements contain inter-dependent clauses: "Revenue target is GHS X billion… this represents a Y% increase over the 2024 outturn of GHS Z billion." Splitting at 256 tokens may sever the reference from the value it explains, causing retrieval to return an incomplete answer.

**Why not larger (1024)?**
At 1024 tokens per chunk, Top-k=5 retrieval injects 5,120 tokens of context. With Claude's system prompt and the user query, this risks hitting the context window limit for claude-haiku. 512 keeps headroom for the full pipeline.

---

### 2b. CSV — Row-Window Chunking

**Chosen configuration: 20 rows, 3-row overlap**

#### Justification

Each row represents one constituency's election result. Rows are short (~30–60 tokens when serialised). A single-row chunk is too small — it would produce thousands of micro-chunks and increase FAISS search time significantly.

| Parameter | Value | Reasoning |
|---|---|---|
| Chunk size | 20 rows | Groups results by natural geographic clustering (constituencies per region ≈ 15–25). |
| Overlap | 3 rows | Boundary constituencies appear in two adjacent chunks, preventing orphaning. |
| Serialisation | Key: Value pipe-delimited text | Structured text the embedding model can parse semantically. |

**Row serialisation example:**
```
Constituency: Ablekuma Central | Region: Greater Accra | Npp Votes: 18423 | Ndc Votes: 21045 | Valid Votes: 40210 | Winner: Ndc
```

This format is human-readable AND embedding-friendly. A query like *"Who won Ablekuma Central?"* will match this text through semantic similarity.

---

## 3. COMPARATIVE ANALYSIS — EXPECTED RESULTS

After running `part_a_data_engineering.py`, the `logs/chunking_analysis.json` file will contain:

### PDF Configurations

| Config | Chunks | Avg tokens | Std tokens | Coverage |
|---|---|---|---|---|
| Small  (256 / 32 ov)  | ~high  | ~256 | low | ~1.14 |
| **Medium (512 / 64 ov)** | **~medium** | **~512** | **low** | **~1.14** |
| Large  (1024 / 128 ov) | ~low  | ~1024 | low | ~1.14 |

**Coverage > 1.0** is expected and correct — overlap means the corpus is covered 1.14× (overlap_ratio = 64/512 ≈ 0.125 → coverage = 1/(1−0.125) ≈ 1.14).

**Retrieval quality proxy:**
- Small chunks → higher precision, lower recall per chunk (risk: answer split across 2 chunks)
- Medium chunks → balance of precision and recall **(chosen)**
- Large chunks → lower precision, possible noise injection into LLM context

### CSV Configurations

| Config | Chunks | Notes |
|---|---|---|
| 10 rows / 2 ov | more chunks | Finer grain; useful if queries target specific constituencies |
| **20 rows / 3 ov** | **medium** | **Chosen — regional groupings natural** |
| 40 rows / 5 ov | fewer chunks | Risk of mixing multiple regions; reduces query precision |

---

## 4. OUTPUT FILES

After running Part A:
```
chunks/
  csv_chunks.json    ← list of dicts, each with chunk_id, text, metadata
  pdf_chunks.json    ← list of dicts, each with chunk_id, text, pages, metadata
data/
  Ghana_Election_Result_CLEAN.csv
logs/
  part_a.log
  chunking_analysis.json
```

Each chunk dict structure:
```json
{
  "chunk_id": "pdf_0042",
  "source": "2025-Budget-Statement.pdf",
  "type": "pdf",
  "token_start": 21504,
  "token_end": 22015,
  "pages": [87, 88],
  "num_tokens": 512,
  "text": "...",
  "char_len": 2834,
  "chunk_hash": "a3f9..."
}
```

The `chunk_hash` (MD5) enables deduplication in future pipeline runs without re-processing the full corpus.
