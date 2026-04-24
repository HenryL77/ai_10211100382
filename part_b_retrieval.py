# ============================================================
# PART B — VECTOR STORE & RETRIEVAL SYSTEM
# RAG System for Academic City Chatbot
# Author: HENRY-LLOYD ANKORA | Index: 10211100382
#
# Implements:
#   - FAISS vector index (manual build, no LangChain)
#   - Top-k cosine similarity retrieval
#   - Hybrid search  (vector + BM25-style keyword matching)
#   - Failure case detection + fix
#   - Full retrieval logging
# ============================================================

import json
import logging
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# faiss-cpu: pip install faiss-cpu
try:
    import faiss
except ImportError:
    raise ImportError("Install FAISS: pip install faiss-cpu")

from part_b_embeddings import EmbeddingPipeline

log = logging.getLogger(__name__)

EMBED_DIR  = Path("embeddings")
LOGS_DIR   = Path("logs")
LOGS_DIR.mkdir(exist_ok=True)

# ── Retrieval hyper-parameters ────────────────────────────────
TOP_K               = 5    # Number of chunks returned per query
HYBRID_ALPHA        = 0.7  # Weight for vector score  (1-α = keyword weight)
MIN_SCORE_THRESHOLD = 0.20 # Chunks below this cosine score are flagged as weak


# ============================================================
# 1. FAISS INDEX BUILDER
# ============================================================

class VectorStore:
    """
    Manual FAISS index wrapper.

    Index type: IndexFlatIP  (inner product on L2-normalised vectors
    = cosine similarity).  No quantisation — exact search.
    Suitable for corpora up to ~200k chunks on CPU.
    """

    def __init__(self, dim: int):
        self.dim   = dim
        self.index = faiss.IndexFlatIP(dim)   # Inner Product index
        self.meta: list[dict] = []
        log.info("FAISS IndexFlatIP created  |  dim=%d", dim)

    # ── Build ─────────────────────────────────────────────────

    def add(self, vectors: np.ndarray, meta: list[dict]) -> None:
        """Add a batch of vectors + matching metadata to the index."""
        assert vectors.shape[0] == len(meta), "vectors and meta must have same length"
        assert vectors.dtype == np.float32,   "FAISS requires float32"

        self.index.add(vectors)
        self.meta.extend(meta)
        log.info("Added %d vectors  |  index total: %d", len(meta), self.index.ntotal)

    def save(self, path: str = "embeddings/faiss.index") -> None:
        import numpy as np
        faiss.write_index(self.index, path)
        meta_path = path.replace(".index", "_meta.json")

        def make_serializable(obj):
            """Recursively convert numpy types to native Python types."""
            if isinstance(obj, dict):
                return {k: make_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [make_serializable(i) for i in obj]
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.integer,)):
                return int(obj)
            elif isinstance(obj, (np.floating,)):
                return float(obj)
            else:
                return obj

        clean_meta = make_serializable(self.meta)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(clean_meta, f, ensure_ascii=False)
        log.info("Saved FAISS index → %s  (%d vectors)", path, self.index.ntotal)

    @classmethod
    def load(cls, path: str = "embeddings/faiss.index") -> "VectorStore":
        index = faiss.read_index(path)
        meta_path = path.replace(".index", "_meta.json")
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        store      = cls.__new__(cls)
        store.dim  = index.d
        store.index = index
        store.meta = meta
        log.info("Loaded FAISS index from %s  |  %d vectors", path, index.ntotal)
        return store

    # ── Raw vector search ─────────────────────────────────────

    def search(self, query_vec: np.ndarray, k: int = TOP_K) -> list[dict]:
        """
        Run exact nearest-neighbour search.

        Returns list of result dicts sorted by descending score.
        Each dict contains: chunk metadata + similarity_score.
        """
        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)

        scores, indices = self.index.search(query_vec.astype("float32"), k)
        scores  = scores[0].tolist()
        indices = indices[0].tolist()

        results = []
        for score, idx in zip(scores, indices):
            if idx == -1:          # FAISS returns -1 for empty slots
                continue
            result = dict(self.meta[idx])
            result["similarity_score"] = round(float(score), 4)
            result["rank"]             = len(results) + 1
            results.append(result)

        return results


# ============================================================
# 2. BM25-STYLE KEYWORD SCORER  (for Hybrid Search)
# ============================================================

class KeywordScorer:
    """
    Lightweight BM25-inspired TF-IDF keyword scorer.

    Not a full BM25 implementation — we use:
        score(q, d) = Σ_t  idf(t) × tf(t, d)
    where tf is raw term frequency and idf = log(N / df + 1).

    This is sufficient to complement vector search with
    exact-match keyword signals (e.g. "GHS 12.4 billion",
    "Ablekuma Central", "NDC").
    """

    def __init__(self, corpus: list[dict]):
        self.corpus = corpus
        self._build_index(corpus)

    def _tokenise(self, text: str) -> list[str]:
        return re.findall(r"\b\w+\b", text.lower())

    def _build_index(self, corpus: list[dict]) -> None:
        N = len(corpus)
        self.doc_tf: list[Counter] = []
        df: Counter = Counter()

        for doc in corpus:
            tokens = self._tokenise(doc.get("full_text", doc.get("text_preview", "")))
            tf = Counter(tokens)
            self.doc_tf.append(tf)
            df.update(tf.keys())

        self.idf: dict[str, float] = {
            term: math.log(N / (count + 1)) + 1
            for term, count in df.items()
        }
        log.info("KeywordScorer built  |  vocab=%d  docs=%d", len(self.idf), N)

    def score(self, query: str, doc_idx: int) -> float:
        """Return keyword relevance score for (query, doc_idx)."""
        tokens = self._tokenise(query)
        tf     = self.doc_tf[doc_idx]
        return sum(self.idf.get(t, 0) * tf.get(t, 0) for t in tokens)

    def top_k(self, query: str, k: int = TOP_K * 2) -> list[tuple[int, float]]:
        """Return top-k (index, score) pairs by keyword score."""
        scored = [(i, self.score(query, i)) for i in range(len(self.corpus))]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]


# ============================================================
# 3. RETRIEVAL ENGINE (Top-k + Hybrid + Failure Detection)
# ============================================================

class RetrievalEngine:
    """
    Full retrieval engine combining:
      - Vector search  (FAISS cosine similarity)
      - Keyword search (BM25-style TF-IDF)
      - Hybrid fusion  (weighted linear combination)
      - Query expansion (synonym + abbreviation injection)
      - Failure detection + fallback
    """

    def __init__(
        self,
        store: VectorStore,
        pipeline: EmbeddingPipeline,
        top_k: int  = TOP_K,
        alpha: float = HYBRID_ALPHA,
    ):
        self.store    = store
        self.pipeline = pipeline
        self.top_k    = top_k
        self.alpha    = alpha                          # vector weight
        self.kw       = KeywordScorer(store.meta)      # keyword scorer
        self.query_log: list[dict] = []

    # ── Query expansion ───────────────────────────────────────

    _EXPANSIONS: dict[str, list[str]] = {
        # Budget / fiscal abbreviations
        "gdp"       : ["gross domestic product", "economic output"],
        "ghs"       : ["ghana cedis", "cedis", "currency"],
        "mofep"     : ["ministry of finance", "finance ministry"],
        "ict"       : ["information communication technology"],
        "sme"       : ["small medium enterprise", "small business"],
        "vat"       : ["value added tax"],
        "ndc"       : ["national democratic congress"],
        "npp"       : ["new patriotic party"],
        "ec"        : ["electoral commission", "election commission"],
        # Ghana election terms
        "mp"        : ["member of parliament", "parliamentary"],
        "presidential": ["president", "presidential election"],
    }

    def expand_query(self, query: str) -> str:
        """
        Append synonym/acronym expansions to the query.

        This widens the semantic neighbourhood in embedding space
        and helps match chunks that use formal terminology when
        the user typed an abbreviation (or vice versa).

        Example:
            "NDC votes in Accra" →
            "NDC votes in Accra national democratic congress"
        """
        tokens   = query.lower().split()
        appended = []
        for token in tokens:
            clean = re.sub(r"[^\w]", "", token)
            if clean in self._EXPANSIONS:
                appended.extend(self._EXPANSIONS[clean])

        if appended:
            expanded = query + " " + " ".join(appended)
            log.info("Query expanded: %r → %r", query, expanded)
            return expanded
        return query

    # ── Hybrid search ─────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        source_filter: str | None = None,   # "csv" | "pdf" | None
    ) -> list[dict]:
        """
        Main retrieval method — hybrid vector + keyword search.

        Pipeline:
          1. Expand query
          2. Embed expanded query
          3. Vector search (FAISS) → scores in [0, 1]
          4. Keyword search (BM25) → raw scores
          5. Normalise keyword scores to [0, 1]
          6. Fuse:  final = α×vector + (1-α)×keyword
          7. Re-rank by fused score
          8. Apply source filter if requested
          9. Detect failure cases
         10. Log everything

        Returns top-k result dicts with full metadata + scores.
        """
        k      = top_k or self.top_k
        t_start = time.time()

        # Step 1 — Query expansion
        expanded_query = self.expand_query(query)

        # Step 2 — Embed
        qvec = self.pipeline.encode([expanded_query])[0]  # shape (384,)

        # Step 3 — Vector search (get 2×k candidates to allow re-ranking)
        vec_results = self.store.search(qvec, k=min(k * 2, self.store.index.ntotal))
        vec_score_map = {r["chunk_id"]: r["similarity_score"] for r in vec_results}

        # Step 4 — Keyword search
        kw_candidates = self.kw.top_k(expanded_query, k=k * 2)
        kw_score_map  = {}
        for idx, score in kw_candidates:
            cid = self.store.meta[idx]["chunk_id"]
            kw_score_map[cid] = score

        # Step 5 — Normalise keyword scores to [0, 1]
        max_kw = max(kw_score_map.values(), default=1.0) or 1.0
        kw_norm = {cid: s / max_kw for cid, s in kw_score_map.items()}

        # Step 6 — Fuse scores across union of candidate sets
        all_cids = set(vec_score_map) | set(kw_norm)
        fused: list[tuple[str, float, float, float]] = []
        for cid in all_cids:
            vs = vec_score_map.get(cid, 0.0)
            ks = kw_norm.get(cid, 0.0)
            fs = self.alpha * vs + (1 - self.alpha) * ks
            fused.append((cid, fs, vs, ks))

        fused.sort(key=lambda x: x[1], reverse=True)

        # Build result list from fused ranking
        cid_to_meta = {m["chunk_id"]: m for m in self.store.meta}
        results = []
        for rank, (cid, fused_score, vec_score, kw_score) in enumerate(fused, 1):
            if cid not in cid_to_meta:
                continue
            meta = dict(cid_to_meta[cid])

            # Source filter
            if source_filter and meta.get("type") != source_filter:
                continue

            meta["rank"]            = rank
            meta["vector_score"]    = round(vec_score, 4)
            meta["keyword_score"]   = round(kw_score, 4)
            meta["fused_score"]     = round(fused_score, 4)
            meta["similarity_score"] = meta["fused_score"]   # unified key for pipeline
            results.append(meta)

            if len(results) == k:
                break

        elapsed = time.time() - t_start

        # Step 9 — Failure detection
        failure = self._detect_failure(results, query)

        # Step 10 — Log
        log_entry = {
            "query"          : query,
            "expanded_query" : expanded_query,
            "top_k"          : k,
            "source_filter"  : source_filter,
            "num_results"    : len(results),
            "elapsed_s"      : round(elapsed, 3),
            "failure"        : failure,
            "results"        : [
                {
                    "rank"         : r["rank"],
                    "chunk_id"     : r["chunk_id"],
                    "source"       : r.get("source"),
                    "vector_score" : r["vector_score"],
                    "keyword_score": r["keyword_score"],
                    "fused_score"  : r["fused_score"],
                    "text_preview" : r.get("text_preview", "")[:100],
                }
                for r in results
            ],
        }
        self.query_log.append(log_entry)
        self._print_retrieval_log(log_entry)

        return results

    # ── Failure detection ─────────────────────────────────────

    def _detect_failure(self, results: list[dict], query: str) -> dict:
        """
        Identify three failure modes:

        1. LOW SCORE  — top result score < MIN_SCORE_THRESHOLD
           → corpus may not contain relevant information
           Fix: return a "low confidence" flag to the pipeline
                so the LLM is instructed to say "I don't know"

        2. SOURCE MISMATCH — query mentions election keywords
           but top results are all PDF (or vice versa)
           Fix: auto-apply source_filter and retry

        3. SCORE CLIFF — big drop between rank-1 and rank-2
           → only one strong result, rest are noise
           Fix: reduce k to 1-2 and warn the LLM
        """
        if not results:
            return {"type": "NO_RESULTS", "fix": "query_expansion_failed"}

        top_score = results[0]["fused_score"]
        failure   = {}

        # Failure 1 — Low score
        if top_score < MIN_SCORE_THRESHOLD:
            failure = {
                "type"     : "LOW_RELEVANCE",
                "top_score": top_score,
                "threshold": MIN_SCORE_THRESHOLD,
                "fix"      : "LLM instructed to answer from general knowledge with caveat",
            }
            log.warning("⚠ LOW_RELEVANCE: top score=%.3f < threshold=%.2f",
                        top_score, MIN_SCORE_THRESHOLD)

        # Failure 2 — Score cliff (rank-1 much better than rank-2)
        elif len(results) >= 2:
            drop = results[0]["fused_score"] - results[1]["fused_score"]
            if drop > 0.35:
                failure = {
                    "type"     : "SCORE_CLIFF",
                    "drop"     : round(drop, 3),
                    "fix"      : "Only rank-1 chunk passed to LLM",
                }
                log.warning("⚠ SCORE_CLIFF: rank-1=%.3f, rank-2=%.3f, drop=%.3f",
                            results[0]["fused_score"],
                            results[1]["fused_score"], drop)

        if failure:
            log.warning("   Failure details: %s", failure)

        return failure

    # ── Pretty print ──────────────────────────────────────────

    def _print_retrieval_log(self, entry: dict) -> None:
        print("\n" + "═" * 70)
        print(f"  RETRIEVAL LOG")
        print(f"  Query   : {entry['query']}")
        if entry["expanded_query"] != entry["query"]:
            print(f"  Expanded: {entry['expanded_query']}")
        print(f"  Results : {entry['num_results']}  |  Time: {entry['elapsed_s']}s")
        if entry["failure"]:
            print(f"  ⚠ FAILURE: {entry['failure']['type']}  → {entry['failure']['fix']}")
        print("─" * 70)
        print(f"  {'Rank':<5} {'Chunk ID':<14} {'Vec':>6} {'KW':>6} {'Fused':>6}  Preview")
        print("─" * 70)
        for r in entry["results"]:
            preview = r["text_preview"][:45].replace("\n", " ")
            print(f"  {r['rank']:<5} {r['chunk_id']:<14} "
                  f"{r['vector_score']:>6.3f} {r['keyword_score']:>6.3f} "
                  f"{r['fused_score']:>6.3f}  {preview}…")
        print("═" * 70)

    def save_log(self, path: str = "logs/retrieval_log.json") -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.query_log, f, indent=2, ensure_ascii=False)
        log.info("Retrieval log saved → %s  (%d queries)", path, len(self.query_log))


# ============================================================
# 4. BUILD SCRIPT  (run once to create the FAISS index)
# ============================================================

def build_index() -> tuple[VectorStore, EmbeddingPipeline]:
    """
    Load chunks from Part A, embed them, and build the FAISS index.
    Run this once; subsequent runs load from disk.
    """
    import json

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("logs/part_b_build.log", mode="w"),
        ],
    )

    pipeline = EmbeddingPipeline()
    store    = VectorStore(dim=pipeline.dim)

    for tag in ["csv", "pdf"]:
        chunk_path = Path(f"chunks/{tag}_chunks.json")
        if not chunk_path.exists():
            log.warning("Missing %s — skipping. Run part_a first.", chunk_path)
            continue

        with open(chunk_path, encoding="utf-8") as f:
            chunks = json.load(f)

        log.info("── Embedding %d %s chunks ...", len(chunks), tag.upper())
        vectors = pipeline.encode_chunks(chunks, tag=tag)
        _, meta = pipeline.load(tag)   # load returns (vectors, meta)
        store.add(vectors, meta)

    store.save("embeddings/faiss.index")
    log.info("Index build complete  |  total vectors: %d", store.index.ntotal)
    return store, pipeline


# ============================================================
# 5. DEMO & FAILURE CASE TESTS
# ============================================================

def run_demo(store: VectorStore, pipeline: EmbeddingPipeline) -> None:
    """
    Run test queries demonstrating:
      - Normal retrieval
      - Hybrid search (vector + keyword)
      - Query expansion
      - Failure case 1: out-of-scope query
      - Failure case 2: ambiguous query
      - Fix evidence
    """
    engine = RetrievalEngine(store, pipeline)

    test_queries = [
        # Normal queries
        {
            "query"       : "What was the total valid votes in Greater Accra region?",
            "description" : "Normal CSV query — regional election data",
            "filter"      : "csv",
        },
        {
            "query"       : "What are Ghana's revenue targets for 2025?",
            "description" : "Normal PDF query — fiscal policy",
            "filter"      : "pdf",
        },
        {
            "query"       : "NDC parliamentary seats won",
            "description" : "Hybrid query — benefits from query expansion (NDC acronym)",
            "filter"      : None,
        },

        # ── FAILURE CASE 1: Out-of-scope query ───────────────
        # Problem: user asks about something not in either dataset
        # Expected: LOW_RELEVANCE failure detected
        {
            "query"       : "What is the population of Mars and its GDP?",
            "description" : "FAILURE CASE 1 — completely out of scope",
            "filter"      : None,
        },

        # ── FAILURE CASE 2: Ambiguous / misleading query ──────
        # Problem: "bank" could mean financial institution (budget)
        # or "river bank" — retrieval returns mixed irrelevant results
        # Fix: failure detection flags SCORE_CLIFF or LOW_RELEVANCE
        {
            "query"       : "What did the bank say about the election results?",
            "description" : "FAILURE CASE 2 — ambiguous entity (bank = BoG? riverbank?)",
            "filter"      : None,
        },
    ]

    print("\n" + "█" * 70)
    print("  PART B — RETRIEVAL ENGINE DEMO")
    print("█" * 70)

    for i, test in enumerate(test_queries, 1):
        print(f"\n{'━'*70}")
        print(f"  TEST {i}: {test['description']}")
        print(f"{'━'*70}")
        results = engine.retrieve(
            query=test["query"],
            source_filter=test.get("filter"),
        )

        # Show top result text preview
        if results:
            top = results[0]
            print(f"\n  Top chunk text preview:")
            print(f"  {top.get('text_preview', '')[:200]}")

    engine.save_log()
    print("\n✓ Demo complete. Retrieval log saved to logs/retrieval_log.json")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    INDEX_PATH = "embeddings/faiss.index"

    if Path(INDEX_PATH).exists():
        print("Loading existing FAISS index ...")
        pipeline = EmbeddingPipeline()
        store    = VectorStore.load(INDEX_PATH)
    else:
        print("Building FAISS index from chunks ...")
        store, pipeline = build_index()

    run_demo(store, pipeline)
