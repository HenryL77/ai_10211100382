# ============================================================
# PART F — ARCHITECTURE & SYSTEM DESIGN
# Ghana Elections Chatbot
# Author: HENRY-LLOYD ANKORA | Index: 10211100382
# ============================================================

## 1. SYSTEM ARCHITECTURE OVERVIEW

The system is a five-layer RAG pipeline. Each layer is implemented
as an independent Python module — no end-to-end framework (no
LangChain, no LlamaIndex). Layers communicate via plain Python
objects (dicts, numpy arrays, JSON files).

```
┌─────────────────────────────────────────────────────────────┐
│                     STREAMLIT UI  (app.py)                  │
│          Query input │ Chunk display │ Response panel        │
└───────────────────────────┬─────────────────────────────────┘
                            │ user query (str)
┌───────────────────────────▼─────────────────────────────────┐
│               QUERY PROCESSING  (part_d_pipeline.py)        │
│   Stage 1: receive + log query                              │
│   Query Expansion → acronym/synonym injection               │
└───────────────────────────┬─────────────────────────────────┘
                            │ expanded query (str)
┌───────────────────────────▼─────────────────────────────────┐
│            RETRIEVAL ENGINE  (part_b_retrieval.py)          │
│                                                             │
│  ┌─────────────────────┐   ┌──────────────────────────┐    │
│  │  FAISS IndexFlatIP  │   │  BM25-style KeywordScorer│    │
│  │  (vector search)    │   │  (keyword search)        │    │
│  └──────────┬──────────┘   └──────────────┬───────────┘    │
│             │ vector scores                │ keyword scores  │
│             └──────────────┬──────────────┘                 │
│                            │ hybrid fusion (α=0.7/0.3)      │
│                    Failure Detection                         │
│              LOW_RELEVANCE │ SCORE_CLIFF │ NO_RESULTS        │
└───────────────────────────┬─────────────────────────────────┘
                            │ top-k chunks + scores + failure flag
┌───────────────────────────▼─────────────────────────────────┐
│         CONTEXT WINDOW MANAGER  (part_c_prompt_engineering) │
│   Filter (score < 0.25) → Re-rank → Truncate (2500 tokens)  │
└───────────────────────────┬─────────────────────────────────┘
                            │ formatted context string
┌───────────────────────────▼─────────────────────────────────┐
│           PROMPT BUILDER  (part_c_prompt_engineering)        │
│   Template v3: AcityBot persona + failure instruction        │
│   + conversation memory injection  (Part G)                  │
└───────────────────────────┬─────────────────────────────────┘
                            │ final prompt (str)
┌───────────────────────────▼─────────────────────────────────┐
│              CLAUDE LLM  (Anthropic API)                     │
│              claude-haiku-4-5-20251001                       │
└───────────────────────────┬─────────────────────────────────┘
                            │ response (str)
┌───────────────────────────▼─────────────────────────────────┐
│              MEMORY STORE  (part_g_memory_rag.py)            │
│   Compress + store turn → persist to memory_store.json       │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. DATA FLOW

### Offline (one-time setup)

```
Ghana_Election_Result.csv ──┐
                            ├─► part_a_data_engineering.py
2025-Budget-Statement.pdf ──┘         │
                                      ▼
                              chunks/csv_chunks.json
                              chunks/pdf_chunks.json
                                      │
                                      ▼
                              part_b_embeddings.py
                         (sentence-transformers encode)
                                      │
                                      ▼
                              embeddings/csv_vectors.npy
                              embeddings/pdf_vectors.npy
                                      │
                                      ▼
                              part_b_retrieval.py
                            (FAISS IndexFlatIP.add)
                                      │
                                      ▼
                              embeddings/faiss.index  ◄── ready for queries
```

### Online (per query)

```
User types query in Streamlit
        │
        ▼
[Stage 1] Query received
   └─ expand: "NDC" → "NDC national democratic congress"
        │
        ▼
[Stage 2] Retrieval
   ├─ embed expanded query → float32[384]
   ├─ FAISS.search(k=10) → vector scores
   ├─ KeywordScorer.top_k(k=10) → keyword scores
   ├─ fuse: 0.7×vec + 0.3×kw → fused scores
   ├─ detect failure (LOW_RELEVANCE / SCORE_CLIFF)
   └─ return top-5 chunks with all scores
        │
        ▼
[Stage 3] Context selection
   ├─ filter: drop chunks < 0.25 score
   ├─ re-rank: sort by fused score desc
   └─ truncate: stop at 2500 token budget
        │
        ▼
[Stage 4] Prompt construction
   ├─ inject retrieved context (numbered chunks)
   ├─ inject conversation memory (last 3 turns)
   └─ inject failure instruction (if failure detected)
        │
        ▼
[Stage 5] Claude API call
   └─ return response with [CHUNK N] citations
        │
        ▼
[Stage 6] Memory storage (Part G)
   └─ compress turn → store to memory_store.json
        │
        ▼
Streamlit renders:
  Tab 1: Response
  Tab 2: Retrieved chunks + scores
  Tab 3: Context + full prompt
  Tab 4: Pipeline log (all 5 stages)
```

---

## 3. COMPONENT INTERACTION MAP

| Component | Inputs from | Outputs to |
|---|---|---|
| `part_a_data_engineering.py` | Raw CSV + PDF files | `chunks/*.json` |
| `part_b_embeddings.py` | chunk JSON files | `embeddings/*.npy`, `*_meta.json` |
| `part_b_retrieval.py` (VectorStore) | `.npy` + `faiss.index` | Top-k chunk dicts |
| `part_b_retrieval.py` (RetrievalEngine) | User query + VectorStore | Ranked chunks + failure flag |
| `part_c_prompt_engineering.py` (ContextWindowManager) | Ranked chunks | Filtered context string |
| `part_c_prompt_engineering.py` (PromptTemplate) | Context + query + failure | Final prompt string |
| `part_d_pipeline.py` (RAGPipeline) | User query | Full result dict + StageLogger |
| `part_e_evaluation.py` | RAGPipeline + PureLLM | Metrics JSON |
| `part_g_memory_rag.py` | Past turns | Memory-augmented prompt |
| `app.py` | RAGPipeline + MemoryRAG | Streamlit UI |

---

## 4. WHY THIS DESIGN IS SUITABLE FOR THE DOMAIN

### 4a. Two heterogeneous data sources

The domain requires answering questions about two structurally
different sources simultaneously — a structured CSV (tabular,
row-level election results) and an unstructured PDF (dense policy
prose). The modular chunking strategy (row-window for CSV,
token-window for PDF) handles each appropriately rather than
applying one-size-fits-all chunking.

### 4b. Hybrid search for named entities

Ghana election data contains many proper nouns: constituency names
("Ablekuma Central"), party abbreviations ("NDC", "NPP"), and
exact figures ("18,423 votes"). Pure vector search struggles with
these — the embedding space does not reliably distinguish "Ablekuma
North" from "Ablekuma West" since both have similar semantics.
The BM25-style keyword layer catches exact-match signals that the
vector layer misses.

### 4c. Hallucination control for policy domain

In a government budget context, exact figures are critical — saying
"GHS 190 billion" when the correct answer is "GHS 194.4 billion"
is a meaningful error. The three-layer hallucination control (chunk
score filtering + prompt constraint + citation enforcement) addresses
this more rigorously than a single guardrail would.

### 4d. Failure detection for low-coverage queries

No RAG system can answer questions outside its corpus. For an
Academic City chatbot, users may ask about topics not covered in
the two datasets (e.g., university fees, course schedules). The
failure detection system prevents silent hallucination in these
cases by flagging low-relevance retrievals and adjusting the prompt
instruction accordingly.

### 4e. Stateless retrieval + stateful memory

The FAISS index is stateless (read-only at query time), which
makes it safe to serve multiple concurrent users without locking.
Conversation memory (Part G) is stored per-session, so different
users get independent memory without interference.

---

## 5. DESIGN TRADE-OFFS

| Decision | Alternative | Reason chosen |
|---|---|---|
| `IndexFlatIP` (exact search) | `IndexIVFFlat` (approximate) | Corpus < 10k vectors — exact search fast enough; no accuracy loss |
| `all-MiniLM-L6-v2` (384-dim) | `all-mpnet-base-v2` (768-dim) | 5× faster; CPU-compatible; sufficient for this corpus size |
| Token-window chunking (PDF) | Sentence-boundary chunking | Sentence splitters (spaCy) add a dependency; token windows are simpler and predictable |
| Streamlit UI | Flask + React | Streamlit ships a production-grade UI in ~200 lines; appropriate for a course project |
| Claude Haiku | Claude Sonnet | Haiku is 10× cheaper; adequate for retrieval-augmented tasks where the LLM only needs to read and summarise retrieved context |
| Manual BM25 | Elasticsearch | No external service dependency; runs entirely on local machine |

---

## 6. SCALABILITY CONSIDERATIONS

The current design is suitable for a corpus of up to ~50,000 chunks
on a single machine. For a production Academic City deployment with
larger corpora, the following changes would be needed:

- **FAISS → `IndexIVFFlat` or `IndexHNSWFlat`** for sub-linear
  search time at >100k vectors
- **Chunking → database-backed** (SQLite or PostgreSQL) instead of
  JSON files, to support incremental updates without re-encoding
- **Embedding service** → batch API or GPU inference for faster
  re-indexing when documents change
- **Memory store** → Redis or PostgreSQL for multi-user session
  persistence instead of per-file JSON
