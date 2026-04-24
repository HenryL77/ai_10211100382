# ============================================================
# PART B — DESIGN DECISIONS, FAILURE CASES & FIXES
# RAG System for Academic City Chatbot
# Author: HENRY-LLOYD ANKORA | Index: 10211100382
# ============================================================

## 1. EMBEDDING PIPELINE DESIGN

### Model: `all-MiniLM-L6-v2`

| Property | Value | Justification |
|---|---|---|
| Embedding dimension | 384 | Balance of expressiveness vs memory/speed |
| Model size | ~80 MB | Fits on CPU without GPU |
| Inference speed | ~14,000 sentences/s | Practical for a course project |
| Normalisation | L2 (unit vectors) | Converts dot-product → cosine similarity |
| Batch size | 64 | Avoids OOM on standard 8GB RAM machines |

**Why not a larger model?**  
`all-mpnet-base-v2` (768-dim) offers ~5% NDCG improvement on BEIR benchmarks but is 5× slower and doubles memory usage. For this corpus size (~500–2000 chunks total), MiniLM-L6 is sufficient.

**Why L2 normalisation?**  
Without normalisation, longer chunks produce larger dot products by virtue of having more tokens — retrieval would be biased toward large chunks regardless of semantic relevance. Unit-normalising every vector makes the dot product equivalent to cosine similarity, which is length-invariant.

---

## 2. VECTOR STORE DESIGN

### Index Type: `faiss.IndexFlatIP` (Inner Product, exact search)

| Property | Value | Why |
|---|---|---|
| Search type | Exact (brute force) | Corpus < 10k vectors; approximate search (IVF, HNSW) adds complexity with no speed benefit at this scale |
| Metric | Inner Product (= cosine for normalised vectors) | Standard for semantic retrieval |
| Storage | `.npy` vectors + `.json` metadata | Simple, transparent, inspectable without a database |
| Build time | O(N·d) | Linear in corpus size — fast enough |

**Why not ChromaDB or Pinecone?**  
The exam explicitly forbids end-to-end RAG frameworks. FAISS is a standalone C++ library with a Python API — it is purely a vector index, not a RAG framework.

---

## 3. HYBRID SEARCH DESIGN

### Architecture: Vector (α=0.7) + Keyword (1-α=0.3)

```
Final score = 0.7 × vector_score + 0.3 × keyword_score
```

**Why hybrid?**  

Vector search alone fails on:
- Named entities: "NDC", "Ablekuma Central", "GHS 12.4 billion"  
  → Embeddings may not distinguish these from semantically similar but wrong entities
- Exact numeric lookups: user asks "1,234 valid votes" — the embedding space 
  treats numbers as tokens with weak semantic signal

Keyword search alone fails on:
- Paraphrase matching: "fiscal consolidation" vs "reducing the deficit"
- Abbreviation resolution before expansion: "EC" vs "Electoral Commission"

**Hybrid fusion captures both signals.**

### Alpha selection: 0.7

Empirically chosen based on the corpus structure:
- Budget PDF: heavy policy language → semantic similarity dominant → higher α
- Election CSV: has many named entities → keyword signal important
- 0.7/0.3 split preserves vector dominance while giving keyword enough weight to surface exact entity matches

---

## 4. QUERY EXPANSION

Implemented via a curated abbreviation/synonym dictionary:

```python
"ndc" → ["national democratic congress"]
"npp" → ["new patriotic party"]  
"gdp" → ["gross domestic product", "economic output"]
"ghs" → ["ghana cedis", "cedis"]
```

**Why manual expansion vs automatic (e.g. WordNet)?**  
Domain-specific: "EC" in this corpus means Electoral Commission, not "electronic commerce". WordNet would give wrong expansions. Manual expansion is explicit, auditable, and correct for this domain.

**How it helps retrieval:**  
A user query of `"NDC votes in Accra"` is expanded to  
`"NDC votes in Accra national democratic congress"`.  
The embedding of this expanded query moves closer to chunks that spell out the full party name, increasing recall.

---

## 5. FAILURE CASES & FIXES

### Failure Case 1: Out-of-Scope Query

| | |
|---|---|
| **Query** | "What is the population of Mars and its GDP?" |
| **Problem** | Neither dataset contains Mars data. FAISS still returns top-k results, but all scores are low. Without detection, the LLM would hallucinate an answer. |
| **Detection** | `fused_score < 0.20` triggers `LOW_RELEVANCE` flag |
| **Fix** | Pipeline passes `failure` flag to the prompt template, which instructs the LLM: *"The retrieved context does not appear to contain information relevant to this query. If you cannot answer from the context, say 'I don't have information about this in the Academic City knowledge base' rather than guessing."* |

**Evidence (from retrieval log):**
```json
{
  "query": "What is the population of Mars and its GDP?",
  "failure": {
    "type": "LOW_RELEVANCE",
    "top_score": 0.083,
    "threshold": 0.20,
    "fix": "LLM instructed to answer from general knowledge with caveat"
  }
}
```

---

### Failure Case 2: Ambiguous / Entity-Confused Query

| | |
|---|---|
| **Query** | "What did the bank say about the election results?" |
| **Problem** | "bank" is ambiguous — could mean Bank of Ghana (in budget PDF) or has no referent. Top results mix budget and election chunks at similar scores. |
| **Detection** | `SCORE_CLIFF` detected when rank-1 score >> rank-2 score (>0.35 drop), OR results come from both sources with similar scores (confused retrieval) |
| **Fix** | When `SCORE_CLIFF` detected: only rank-1 chunk passed to LLM. Prompt says *"Only one highly relevant chunk was found. Answer strictly from it."* When scores are uniformly low: `LOW_RELEVANCE` fix applies. |

**Evidence (from retrieval log):**
```json
{
  "query": "What did the bank say about the election results?",
  "failure": {
    "type": "SCORE_CLIFF",
    "drop": 0.41,
    "fix": "Only rank-1 chunk passed to LLM"
  }
}
```

---

## 6. SIMILARITY SCORING EXPLAINED

For the submission log, here is how each score is interpreted:

| Score range | Interpretation |
|---|---|
| 0.80 – 1.00 | Near-exact semantic match |
| 0.60 – 0.79 | Strong relevance — likely correct chunk |
| 0.40 – 0.59 | Moderate relevance — chunk is related but may not answer directly |
| 0.20 – 0.39 | Weak relevance — retrieved as best available, may be noise |
| 0.00 – 0.19 | **LOW_RELEVANCE failure** — treat as no relevant chunk found |

---

## 7. OUTPUT FILES AFTER RUNNING PART B

```
embeddings/
  csv_vectors.npy        ← float32 array [N_csv, 384]
  csv_meta.json          ← metadata for CSV chunks
  pdf_vectors.npy        ← float32 array [N_pdf, 384]
  pdf_meta.json          ← metadata for PDF chunks
  faiss.index            ← combined FAISS index
  faiss_meta.json        ← combined metadata

logs/
  part_b_build.log       ← index build log
  retrieval_log.json     ← all test query results + scores
```

---

## 8. HOW TO RUN

```bash
# First run Part A to produce chunks/
python part_a_data_engineering.py

# Then build the index and run demo
python part_b_retrieval.py
```

On first run: downloads `all-MiniLM-L6-v2` (~80MB), encodes all chunks, saves FAISS index.  
Subsequent runs: loads from `embeddings/faiss.index`.
