# ============================================================
# PART D — FULL RAG PIPELINE
# RAG System for Academic City Chatbot
# Author: HENRY-LLOYD ANKORA | Index: 10211100382
#
# Pipeline:
#   User Query → Retrieval → Context Selection → Prompt → LLM → Response
#
# Every stage is logged independently:
#   - Stage 1: Query received + expansion
#   - Stage 2: Retrieved documents + similarity scores
#   - Stage 3: Context selection (filtered/ranked/truncated chunks)
#   - Stage 4: Final prompt sent to LLM (full text logged)
#   - Stage 5: LLM response + token usage + latency
# ============================================================

import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# ── Local module imports ──────────────────────────────────────
from part_b_embeddings import EmbeddingPipeline
from part_b_retrieval  import VectorStore, RetrievalEngine
from part_c_prompt_engineering import (
    ContextWindowManager,
    PromptTemplate,
    LLMCaller,
)

# ── Logging setup ─────────────────────────────────────────────
LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/part_d_pipeline.log", mode="a"),
    ],
)
log = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────
INDEX_PATH     = "embeddings/faiss.index"
PIPELINE_LOG   = "logs/pipeline_runs.json"
PROMPT_VERSION = 3        # use best prompt from Part C
TOP_K          = 5


# ============================================================
# STAGE LOGGER  — records every pipeline stage independently
# ============================================================

class StageLogger:
    """
    Structured logger for one complete pipeline run.
    Each run captures all 5 stages in a single dict,
    which is appended to logs/pipeline_runs.json.
    """

    def __init__(self, query: str):
        self.run_id    = f"run_{int(time.time()*1000)}"
        self.query     = query
        self.timestamp = datetime.now().isoformat()
        self.stages: dict = {}
        self.t_start   = time.time()

    def log_stage(self, stage_num: int, name: str, data: dict) -> None:
        elapsed = round(time.time() - self.t_start, 3)
        entry   = {"stage": stage_num, "name": name, "elapsed_s": elapsed, **data}
        self.stages[f"stage_{stage_num}"] = entry
        self._print_stage(stage_num, name, data)

    def _print_stage(self, n: int, name: str, data: dict) -> None:
        bar = "─" * 68
        print(f"\n┌{bar}┐")
        print(f"│  STAGE {n}: {name:<59}│")
        print(f"└{bar}┘")
        for k, v in data.items():
            if k in ("full_prompt", "context_text"):
                # Print first 400 chars of long strings
                preview = str(v)[:400].replace("\n", "\n  │  ")
                print(f"  │  {k}:\n  │  {preview}\n  │  [... truncated for display]")
            elif isinstance(v, list):
                print(f"  │  {k}: [{len(v)} items]")
                for item in v[:3]:
                    if isinstance(item, dict):
                        summary = {
                            kk: vv for kk, vv in item.items()
                            if kk in ("chunk_id", "fused_score", "vector_score",
                                      "keyword_score", "source", "rank", "text_preview")
                        }
                        print(f"  │    {summary}")
                    else:
                        print(f"  │    {item}")
                if len(v) > 3:
                    print(f"  │    ... and {len(v)-3} more")
            elif isinstance(v, dict):
                for kk, vv in v.items():
                    print(f"  │  {k}.{kk}: {vv}")
            else:
                val_str = str(v)
                if len(val_str) > 120:
                    val_str = val_str[:120] + "…"
                print(f"  │  {k}: {val_str}")

    def finalise(self) -> dict:
        total = round(time.time() - self.t_start, 3)
        record = {
            "run_id"       : self.run_id,
            "query"        : self.query,
            "timestamp"    : self.timestamp,
            "total_time_s" : total,
            "stages"       : self.stages,
        }
        # Append to persistent log
        existing = []
        if Path(PIPELINE_LOG).exists():
            with open(PIPELINE_LOG, encoding="utf-8") as f:
                try:
                    existing = json.load(f)
                except json.JSONDecodeError:
                    existing = []
        existing.append(record)
        with open(PIPELINE_LOG, "w", encoding="utf-8") as f:
            json.dump(existing, f, indent=2, ensure_ascii=False)
        log.info("Run %s logged → %s  (total: %.2fs)", self.run_id, PIPELINE_LOG, total)
        return record


# ============================================================
# FULL RAG PIPELINE
# ============================================================

class RAGPipeline:
    """
    Wires together all components from Parts A-C into a single
    callable pipeline with per-stage logging.

    Usage:
        pipeline = RAGPipeline()
        pipeline.setup()
        result = pipeline.run("What is Ghana's revenue target for 2025?")
        print(result["response"])
    """

    def __init__(self):
        self.engine      : RetrievalEngine      | None = None
        self.context_mgr : ContextWindowManager | None = None
        self.llm         : LLMCaller            | None = None
        self.ready       = False

    # ── Setup ─────────────────────────────────────────────────

    def setup(self) -> None:
        """Load FAISS index and initialise all components."""
        log.info("=" * 70)
        log.info("RAG PIPELINE SETUP")
        log.info("=" * 70)

        # 1. Embedding model
        log.info("Loading embedding model …")
        pipeline = EmbeddingPipeline()

        # 2. FAISS vector store
        if not Path(INDEX_PATH).exists():
            log.error(
                "FAISS index not found at %s. "
                "Run part_a then part_b first.", INDEX_PATH
            )
            raise FileNotFoundError(f"Missing {INDEX_PATH}")

        log.info("Loading FAISS index …")
        store = VectorStore.load(INDEX_PATH)

        # 3. Retrieval engine
        self.engine = RetrievalEngine(store, pipeline, top_k=TOP_K)

        # 4. Context window manager
        self.context_mgr = ContextWindowManager(
            max_tokens=2500,
            min_score=0.25,
        )

        # 5. LLM caller
        self.llm = LLMCaller()

        self.ready = True
        log.info("Pipeline ready ✓  |  index vectors: %d", store.index.ntotal)

    # ── Main run ──────────────────────────────────────────────

    def run(
        self,
        query: str,
        source_filter: str | None = None,
        prompt_version: int = PROMPT_VERSION,
        top_k: int = TOP_K,
    ) -> dict:
        """
        Execute the full RAG pipeline for a single query.

        Args:
            query          : user's natural language question
            source_filter  : "csv" | "pdf" | None (auto)
            prompt_version : 1, 2, or 3
            top_k          : number of chunks to retrieve

        Returns dict with keys:
            query, expanded_query, retrieved_chunks,
            context_text, used_chunks, full_prompt,
            response, failure, pipeline_log, run_id
        """
        if not self.ready:
            raise RuntimeError("Call pipeline.setup() before pipeline.run()")

        slogger = StageLogger(query)

        print(f"\n{'█'*70}")
        print(f"  RAG PIPELINE RUN")
        print(f"  Query: {query}")
        print(f"  Time : {slogger.timestamp}")
        print(f"{'█'*70}")

        # ══════════════════════════════════════════════════════
        # STAGE 1 — Query received
        # ══════════════════════════════════════════════════════
        expanded = self.engine.expand_query(query)
        slogger.log_stage(1, "Query received & expanded", {
            "original_query" : query,
            "expanded_query" : expanded,
            "source_filter"  : source_filter or "auto (both datasets)",
            "prompt_version" : prompt_version,
            "top_k"          : top_k,
        })

        # ══════════════════════════════════════════════════════
        # STAGE 2 — Retrieval
        # ══════════════════════════════════════════════════════
        retrieved = self.engine.retrieve(
            query=query,
            top_k=top_k,
            source_filter=source_filter,
        )
        failure = self.engine.query_log[-1].get("failure", {})

        slogger.log_stage(2, "Retrieval — documents + similarity scores", {
            "num_retrieved"   : len(retrieved),
            "failure_detected": failure if failure else "None",
            "retrieved_chunks": [
                {
                    "rank"          : r["rank"],
                    "chunk_id"      : r["chunk_id"],
                    "source"        : r.get("source", "?"),
                    "vector_score"  : r.get("vector_score", 0),
                    "keyword_score" : r.get("keyword_score", 0),
                    "fused_score"   : r.get("fused_score", 0),
                    "text_preview"  : r.get("text_preview", "")[:100],
                }
                for r in retrieved
            ],
        })

        # ══════════════════════════════════════════════════════
        # STAGE 3 — Context selection
        # ══════════════════════════════════════════════════════
        context_text, used_chunks = self.context_mgr.build_context(retrieved)

        slogger.log_stage(3, "Context selection — filtered, ranked, truncated", {
            "chunks_retrieved"   : len(retrieved),
            "chunks_after_filter": len(used_chunks),
            "chunks_dropped"     : len(retrieved) - len(used_chunks),
            "min_score_threshold": self.context_mgr.min_score,
            "approx_context_tokens": self.context_mgr._count_tokens(context_text),
            "used_chunk_ids"     : [c["chunk_id"] for c in used_chunks],
            "used_chunk_scores"  : [
                round(c.get("fused_score", c.get("similarity_score", 0)), 3)
                for c in used_chunks
            ],
            "context_text"       : context_text,   # full text for log (truncated in display)
        })

        # ══════════════════════════════════════════════════════
        # STAGE 4 — Prompt construction
        # ══════════════════════════════════════════════════════
        full_prompt = PromptTemplate.format(
            version=prompt_version,
            query=query,
            context=context_text,
            failure=failure if failure else None,
        )

        prompt_tokens = self.context_mgr._count_tokens(full_prompt)
        slogger.log_stage(4, "Prompt construction", {
            "prompt_version"     : prompt_version,
            "failure_flag"       : failure.get("type") if failure else "None",
            "failure_instruction": "Injected" if failure else "Not injected",
            "prompt_word_count"  : len(full_prompt.split()),
            "approx_prompt_tokens": prompt_tokens,
            "full_prompt"        : full_prompt,   # full prompt logged here
        })

        # ══════════════════════════════════════════════════════
        # STAGE 5 — LLM generation
        # ══════════════════════════════════════════════════════
        llm_result = self.llm.call(full_prompt, label=f"pipeline_{query[:30]}")

        slogger.log_stage(5, "LLM generation — response", {
            "model"          : llm_result["model"],
            "input_tokens"   : llm_result["input_tokens"],
            "output_tokens"  : llm_result["output_tokens"],
            "latency_s"      : llm_result["latency_s"],
            "response_length": len(llm_result["response"].split()),
            "response"       : llm_result["response"],
        })

        # ── Final output ──────────────────────────────────────
        print(f"\n{'═'*70}")
        print(f"  FINAL RESPONSE")
        print(f"{'═'*70}")
        print(f"\n{llm_result['response']}\n")
        print(f"{'─'*70}")
        print(f"  Tokens: in={llm_result['input_tokens']} "
              f"out={llm_result['output_tokens']} | "
              f"Latency: {llm_result['latency_s']}s | "
              f"Model: {llm_result['model']}")
        print(f"{'═'*70}\n")

        run_record = slogger.finalise()
        self.llm.save_log("logs/llm_call_log.json")
        self.engine.save_log("logs/retrieval_log.json")

        return {
            "run_id"          : run_record["run_id"],
            "query"           : query,
            "expanded_query"  : expanded,
            "retrieved_chunks": retrieved,
            "used_chunks"     : used_chunks,
            "context_text"    : context_text,
            "full_prompt"     : full_prompt,
            "response"        : llm_result["response"],
            "failure"         : failure,
            "input_tokens"    : llm_result["input_tokens"],
            "output_tokens"   : llm_result["output_tokens"],
            "latency_s"       : llm_result["latency_s"],
            "pipeline_log"    : run_record,
        }

    # ── Batch runner ──────────────────────────────────────────

    def run_batch(self, queries: list[dict]) -> list[dict]:
        """
        Run multiple queries. Each item in queries is a dict:
            {"query": "...", "source_filter": "csv"|"pdf"|None}
        """
        results = []
        for i, q in enumerate(queries, 1):
            log.info("Batch query %d/%d: %s", i, len(queries), q["query"][:60])
            result = self.run(
                query=q["query"],
                source_filter=q.get("source_filter"),
                prompt_version=q.get("prompt_version", PROMPT_VERSION),
            )
            results.append(result)
            time.sleep(0.5)   # small pause between API calls
        return results


# ============================================================
# DEMO — runs the complete pipeline end-to-end
# ============================================================

def run_demo():
    """
    Demonstrate the complete pipeline with 5 representative queries
    spanning both datasets and including one failure case.
    """
    pipeline = RAGPipeline()
    pipeline.setup()

    test_queries = [
        # ── Budget PDF queries ────────────────────────────────
        {
            "query"        : "What is Ghana's total revenue target for 2025?",
            "source_filter": "pdf",
        },
        {
            "query"        : "What are the key fiscal consolidation measures in the 2025 budget?",
            "source_filter": "pdf",
        },

        # ── Election CSV queries ──────────────────────────────
        {
            "query"        : "Which party won the most constituencies in Greater Accra?",
            "source_filter": "csv",
        },
        {
            "query"        : "What were the NDC total votes in the 2024 election?",
            "source_filter": "csv",
        },

        # ── Cross-dataset query (no filter) ───────────────────
        {
            "query"        : "How does Ghana's economic situation relate to the election outcome?",
            "source_filter": None,
        },
    ]

    print("\n" + "█" * 70)
    print("  PART D — FULL RAG PIPELINE DEMO")
    print(f"  Running {len(test_queries)} queries")
    print("█" * 70)

    results = pipeline.run_batch(test_queries)

    # ── Summary table ─────────────────────────────────────────
    print("\n" + "═" * 70)
    print("  PIPELINE RUN SUMMARY")
    print("═" * 70)
    print(f"  {'#':<3} {'Query':<45} {'Chunks':<7} {'Tokens':<8} {'Time'}")
    print("  " + "─" * 66)
    for i, r in enumerate(results, 1):
        q_short = r["query"][:44]
        print(
            f"  {i:<3} {q_short:<45} "
            f"{len(r['used_chunks']):<7} "
            f"{r['input_tokens']:<8} "
            f"{r['latency_s']}s"
        )
    print("═" * 70)
    print(f"\n  All logs saved to logs/pipeline_runs.json")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    if not os.getenv("GEMINI_API_KEY"):
        print("ERROR: Set GEMINI_API_KEY first.")
        print("  Get a free key at: aistudio.google.com")
        print("  Mac/Linux : export GEMINI_API_KEY=your-key-here")
        print("  Windows   : set GEMINI_API_KEY=your-key-here")
        sys.exit(1)

    run_demo()
