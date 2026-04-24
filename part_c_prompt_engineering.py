# ============================================================
# PART C — PROMPT ENGINEERING & GENERATION
# RAG System for Academic City Chatbot
# Author: HENRY-LLOYD ANKORA | Index: 10211100382
#
# Implements:
#   - Multiple prompt template iterations (v1 → v3)
#   - Hallucination control mechanisms
#   - Context window management (rank, truncate, filter)
#   - Experiment runner: same query, different prompts
#   - Evidence logging for submission
# ============================================================

import json
import logging
import time
from datetime import datetime
from pathlib import Path

import os
from openai import OpenAI

log = logging.getLogger(__name__)

LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True)

# ── OpenAI model ──────────────────────────────────────────────
# gpt-4o-mini → cheapest OpenAI model, very capable for RAG tasks
# New accounts get $5 free credit — get key at platform.openai.com
MODEL      = "gpt-4o-mini"
MAX_TOKENS = 1024

# ── Context window budget ─────────────────────────────────────
# Gemini 1.5 Flash context window: 1M tokens (more than enough)
# We reserve:
#   - System prompt       ~300  tokens
#   - User query          ~100  tokens
#   - Retrieved context   ~2500 tokens  (5 chunks × 512 tokens)
#   - LLM response        ~1024 tokens
# Total budget: well within limits. But we still manage context
# deliberately to avoid injecting noisy low-score chunks.
MAX_CONTEXT_TOKENS = 2500
MIN_CHUNK_SCORE    = 0.25   # chunks below this score are filtered out


# ============================================================
# SECTION 1 — CONTEXT WINDOW MANAGER
# ============================================================

class ContextWindowManager:
    """
    Selects, ranks, and truncates retrieved chunks before
    they are injected into the prompt.

    Strategy:
      1. FILTER  — drop chunks below MIN_CHUNK_SCORE
      2. RE-RANK — sort by fused_score descending
      3. TRUNCATE — stop adding chunks once budget exhausted
      4. FORMAT  — produce a clean numbered context block
    """

    def __init__(
        self,
        max_tokens: int  = MAX_CONTEXT_TOKENS,
        min_score: float = MIN_CHUNK_SCORE,
    ):
        self.max_tokens = max_tokens
        self.min_score  = min_score

    def _count_tokens(self, text: str) -> int:
        """Approximate token count: words / 0.75  (industry rule of thumb)."""
        return int(len(text.split()) / 0.75)

    def build_context(self, chunks: list[dict]) -> tuple[str, list[dict]]:
        """
        Filter, rank and truncate chunks.

        Returns:
            context_text  : formatted string to inject into prompt
            used_chunks   : list of chunk dicts that made it in
        """
        # Step 1 — Filter low-score chunks
        filtered = [
            c for c in chunks
            if c.get("fused_score", c.get("similarity_score", 0)) >= self.min_score
        ]
        if not filtered:
            log.warning("All chunks below score threshold — using top-1 regardless")
            filtered = chunks[:1] if chunks else []

        # Step 2 — Re-rank by score descending
        filtered.sort(
            key=lambda c: c.get("fused_score", c.get("similarity_score", 0)),
            reverse=True,
        )

        # Step 3 — Truncate to token budget
        used      = []
        used_toks = 0
        for chunk in filtered:
            text = chunk.get("full_text", chunk.get("text_preview", ""))
            toks = self._count_tokens(text)
            if used_toks + toks > self.max_tokens:
                # Try to fit a truncated version of this chunk
                budget_left = self.max_tokens - used_toks
                if budget_left > 100:   # not worth adding < 100 tokens
                    words = text.split()
                    n     = int(budget_left * 0.75)
                    text  = " ".join(words[:n]) + " [truncated]"
                    chunk = dict(chunk)
                    chunk["full_text"] = text
                    used.append(chunk)
                break
            used.append(chunk)
            used_toks += toks

        # Step 4 — Format context block
        lines = []
        for i, chunk in enumerate(used, 1):
            text   = chunk.get("full_text", chunk.get("text_preview", ""))
            source = chunk.get("source", "unknown")
            score  = chunk.get("fused_score", chunk.get("similarity_score", 0))
            pages  = chunk.get("pages", "")
            page_s = f"  pages {pages}" if pages else ""
            lines.append(
                f"[CHUNK {i} | source: {source}{page_s} | score: {score:.3f}]\n{text}"
            )

        context_text = "\n\n".join(lines)
        log.info(
            "Context built: %d/%d chunks used  |  ~%d tokens",
            len(used), len(chunks), used_toks,
        )
        return context_text, used


# ============================================================
# SECTION 2 — PROMPT TEMPLATES  (v1 → v3 iterations)
# ============================================================

class PromptTemplate:
    """
    Encapsulates a versioned prompt template.
    Each version is a deliberate design iteration
    with specific hallucination-control mechanisms.
    """

    # ── v1 — Naive baseline ───────────────────────────────────
    # Problem: no explicit hallucination guard, no source citation,
    # LLM freely mixes retrieved context with parametric knowledge.
    TEMPLATE_V1 = """\
You are an AI assistant for Academic City university.
Use the context below to answer the user's question.

Context:
{context}

Question: {query}

Answer:"""

    # ── v2 — Structured + hallucination guard ─────────────────
    # Improvement: explicit instruction to stay grounded,
    # admit uncertainty, and cite chunks by number.
    TEMPLATE_V2 = """\
You are a knowledgeable assistant for Academic City university. \
Your answers must be based ONLY on the retrieved context provided below. \
Do NOT use outside knowledge. \
If the context does not contain enough information to answer the question, \
respond with: "I don't have sufficient information in the knowledge base to answer this."

Retrieved Context:
{context}

User Question: {query}

Instructions:
- Answer directly and concisely.
- Cite which chunk(s) you drew from using [CHUNK N] notation.
- If numbers or statistics are mentioned, quote them exactly.
- Do not speculate or invent information.

Answer:"""

    # ── v3 — Role-specific + failure-aware (CHOSEN) ───────────
    # Further improvements:
    #   - Domain persona keeps tone appropriate for Academic City
    #   - Failure flag awareness: if LOW_RELEVANCE detected,
    #     prompt explicitly instructs "say you don't know"
    #   - Structured output request (finding + source + confidence)
    #   - Separate handling for election vs budget queries
    TEMPLATE_V3 = """\
You are AcityBot, an AI assistant for Academic City university in Ghana. \
You answer questions about Ghana's 2025 Budget Statement and Ghana Election Results \
using ONLY the retrieved knowledge base chunks provided below.

STRICT RULES:
1. Base your answer SOLELY on the retrieved chunks. Never fabricate facts.
2. If the retrieved chunks do not contain the answer, say exactly: \
"The knowledge base does not contain information about this topic."
3. Always cite the chunk number(s) you used: [CHUNK N].
4. Quote numbers and statistics verbatim from the chunks — never round or estimate.
5. If a chunk is marked [truncated], note that the source may contain more detail.
{failure_instruction}
Retrieved Knowledge Base Chunks:
{context}

User Question: {query}

Response Format:
**Answer:** [Your answer here, citing [CHUNK N]]
**Confidence:** [High | Medium | Low] — based on chunk relevance scores
**Source(s):** [List chunk IDs and source files used]"""

    @classmethod
    def format(
        cls,
        version: int,
        query: str,
        context: str,
        failure: dict | None = None,
    ) -> str:
        """
        Format a prompt template with context, query, and optional failure flag.

        Args:
            version : 1, 2, or 3
            query   : user's question
            context : formatted context string from ContextWindowManager
            failure : failure dict from RetrievalEngine (or None)
        """
        failure_instruction = ""
        if failure and version == 3:
            ftype = failure.get("type", "")
            if ftype == "LOW_RELEVANCE":
                failure_instruction = (
                    "\n⚠ RETRIEVAL WARNING: The retrieved chunks have low relevance "
                    "scores. The knowledge base may not contain information about this "
                    "query. Strongly prefer responding with 'I don't know' over guessing.\n"
                )
            elif ftype == "SCORE_CLIFF":
                failure_instruction = (
                    "\n⚠ RETRIEVAL NOTE: Only CHUNK 1 has a strong relevance score. "
                    "Base your answer primarily on CHUNK 1 and treat other chunks as "
                    "supplementary.\n"
                )
            elif ftype == "NO_RESULTS":
                failure_instruction = (
                    "\n⚠ RETRIEVAL FAILURE: No relevant chunks were retrieved. "
                    "You must respond: 'The knowledge base does not contain information "
                    "about this topic.'\n"
                )

        templates = {
            1: cls.TEMPLATE_V1,
            2: cls.TEMPLATE_V2,
            3: cls.TEMPLATE_V3,
        }
        template = templates.get(version, cls.TEMPLATE_V3)
        return template.format(
            context=context,
            query=query,
            failure_instruction=failure_instruction,
        )


# ============================================================
# SECTION 3 — LLM CALLER
# ============================================================

class LLMCaller:
    """
    Wraps the OpenAI API using gpt-4o-mini.
    Get a free key at: platform.openai.com
    Set env var: OPENAI_API_KEY=sk-...
    """

    def __init__(self, model: str = MODEL, max_tokens: int = MAX_TOKENS):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY not set.\n"
                "  Windows:   $env:OPENAI_API_KEY='sk-...'\n"
                "  Mac/Linux: export OPENAI_API_KEY=sk-..."
            )
        self.client     = OpenAI(api_key=api_key)
        self.model_name = model
        self.max_tokens = max_tokens
        self.call_log: list[dict] = []

    def call(self, prompt: str, label: str = "") -> dict:
        log.info("Calling %s  [%s] ...", self.model_name, label or "unlabelled")
        t0 = time.time()

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.max_tokens,
            temperature=0.2,
        )

        latency = time.time() - t0
        text    = response.choices[0].message.content
        in_tok  = response.usage.prompt_tokens
        out_tok = response.usage.completion_tokens

        result = {
            "label"        : label,
            "prompt"       : prompt,
            "response"     : text,
            "input_tokens" : in_tok,
            "output_tokens": out_tok,
            "latency_s"    : round(latency, 2),
            "model"        : self.model_name,
            "timestamp"    : datetime.now().isoformat(),
        }

        log.info("  Response received  |  in=%d out=%d tokens  |  %.2fs",
                 in_tok, out_tok, latency)
        self.call_log.append(result)
        return result

    def save_log(self, path: str = "logs/llm_call_log.json") -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.call_log, f, indent=2, ensure_ascii=False)
        log.info("LLM call log saved")


# ============================================================
# SECTION 4 — EXPERIMENT RUNNER
# ============================================================

class PromptExperimentRunner:
    """
    Runs the same query through prompt templates v1, v2, v3
    and logs the differences for comparative analysis.

    This is the evidence required by Part C deliverables:
    'Same query with different prompts — analyse output differences'
    """

    def __init__(self, llm: LLMCaller, context_mgr: ContextWindowManager):
        self.llm         = llm
        self.context_mgr = context_mgr
        self.experiment_log: list[dict] = []

    def run(
        self,
        query: str,
        chunks: list[dict],
        failure: dict | None = None,
        experiment_label: str = "",
    ) -> dict:
        """
        Run query through all three prompt versions.
        Returns a comparison dict with all three responses.
        """
        context_text, used_chunks = self.context_mgr.build_context(chunks)

        print(f"\n{'▓'*70}")
        print(f"  EXPERIMENT: {experiment_label or query[:60]}")
        print(f"  Chunks used: {len(used_chunks)}  |  "
              f"Failure: {failure.get('type') if failure else 'None'}")
        print(f"{'▓'*70}")

        # ── Display retrieved chunks (Part D requirement) ─────
        print("\n  RETRIEVED CHUNKS:")
        for chunk in used_chunks:
            score = chunk.get("fused_score", chunk.get("similarity_score", 0))
            print(f"  [{chunk['chunk_id']}]  score={score:.3f}  "
                  f"source={chunk.get('source','?')}")
            preview = chunk.get("full_text", "")[:150].replace("\n", " ")
            print(f"    {preview}…\n")

        results = {}
        for v in [1, 2, 3]:
            prompt = PromptTemplate.format(
                version=v,
                query=query,
                context=context_text,
                failure=failure,
            )

            print(f"\n  ── PROMPT v{v} ──────────────────────────────────")
            print(f"  Prompt length: {len(prompt.split())} words")
            if v == 3:
                print(f"  Failure instruction injected: "
                      f"{'Yes' if failure else 'No'}")

            response = self.llm.call(prompt, label=f"v{v}_{experiment_label[:20]}")

            print(f"\n  RESPONSE v{v}:")
            print("  " + response["response"].replace("\n", "\n  "))
            print(f"\n  Tokens: in={response['input_tokens']} "
                  f"out={response['output_tokens']}  |  "
                  f"Latency: {response['latency_s']}s")

            results[f"v{v}"] = response

        # ── Comparative analysis ──────────────────────────────
        analysis = self._analyse(results, query)
        print(f"\n  COMPARATIVE ANALYSIS:")
        for line in analysis["summary"]:
            print(f"  {line}")

        experiment = {
            "query"        : query,
            "label"        : experiment_label,
            "failure"      : failure,
            "chunks_used"  : [c["chunk_id"] for c in used_chunks],
            "results"      : results,
            "analysis"     : analysis,
            "timestamp"    : datetime.now().isoformat(),
        }
        self.experiment_log.append(experiment)
        return experiment

    def _analyse(self, results: dict, query: str) -> dict:
        """
        Compute quantitative differences between prompt versions.
        Used as evidence in the submission documentation.
        """
        def has_citation(text: str) -> bool:
            return "[CHUNK" in text

        def has_refusal(text: str) -> bool:
            refusal_phrases = [
                "don't have", "do not have", "cannot find",
                "knowledge base does not", "insufficient information",
                "not contain",
            ]
            return any(p in text.lower() for p in refusal_phrases)

        def has_fabrication_signal(text: str) -> bool:
            # Heuristic: long confident answer with no citation
            return len(text.split()) > 80 and not has_citation(text)

        summary = []
        for v in ["v1", "v2", "v3"]:
            resp = results[v]["response"]
            summary.append(
                f"v{v[-1]}: words={len(resp.split()):<5} | "
                f"citation={'Yes' if has_citation(resp) else 'No '} | "
                f"refusal={'Yes' if has_refusal(resp) else 'No '} | "
                f"fabrication_risk={'Yes' if has_fabrication_signal(resp) else 'No '} | "
                f"tokens_out={results[v]['output_tokens']}"
            )

        return {
            "summary": summary,
            "v1_has_citation"        : has_citation(results["v1"]["response"]),
            "v2_has_citation"        : has_citation(results["v2"]["response"]),
            "v3_has_citation"        : has_citation(results["v3"]["response"]),
            "v1_fabrication_risk"    : has_fabrication_signal(results["v1"]["response"]),
            "v2_fabrication_risk"    : has_fabrication_signal(results["v2"]["response"]),
            "v3_fabrication_risk"    : has_fabrication_signal(results["v3"]["response"]),
            "v1_refusal"             : has_refusal(results["v1"]["response"]),
            "v3_refusal"             : has_refusal(results["v3"]["response"]),
        }

    def save_log(self, path: str = "logs/prompt_experiments.json") -> None:
        # Strip full prompts to keep file manageable — keep first 500 chars
        slim = []
        for exp in self.experiment_log:
            e = dict(exp)
            e["results"] = {
                v: {
                    "response"     : r["response"],
                    "input_tokens" : r["input_tokens"],
                    "output_tokens": r["output_tokens"],
                    "latency_s"    : r["latency_s"],
                    "prompt_preview": r["prompt"][:500] + "...",
                }
                for v, r in exp["results"].items()
            }
            slim.append(e)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(slim, f, indent=2, ensure_ascii=False)
        log.info("Experiment log saved → %s", path)


# ============================================================
# SECTION 5 — STANDALONE TEST  (no retrieval needed)
# ============================================================

def run_experiments_standalone():
    """
    Run prompt experiments using mock chunks so Part C can be
    tested independently from Parts A & B.
    Replace mock_chunks with real retrieval output in Part D.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("logs/part_c.log", mode="w"),
        ],
    )

    # ── Mock retrieved chunks (replace with real retrieval in Part D) ──
    mock_pdf_chunks = [
        {
            "chunk_id"   : "pdf_0042",
            "source"     : "2025-Budget-Statement.pdf",
            "type"       : "pdf",
            "pages"      : [87, 88],
            "fused_score": 0.74,
            "full_text"  : (
                "The Government of Ghana projects total revenue and grants of GHS 194.4 billion "
                "in 2025, equivalent to 18.7 percent of GDP. Tax revenue is projected at "
                "GHS 167.8 billion, representing 16.1 percent of GDP. This represents a "
                "30.2 percent growth over the 2024 projected outturn of GHS 128.9 billion. "
                "The revenue measures include a review of personal income tax bands, "
                "rationalisation of tax exemptions, and improvements in tax administration."
            ),
            "text_preview": "The Government of Ghana projects total revenue and grants...",
        },
        {
            "chunk_id"   : "pdf_0043",
            "source"     : "2025-Budget-Statement.pdf",
            "type"       : "pdf",
            "pages"      : [89],
            "fused_score": 0.61,
            "full_text"  : (
                "Total expenditure and arrears clearance is projected at GHS 242.8 billion "
                "in 2025, representing 23.3 percent of GDP. Compensation of employees is "
                "estimated at GHS 62.4 billion (6.0% of GDP). Interest payments are projected "
                "at GHS 63.5 billion (6.1% of GDP), reflecting the high debt service burden."
            ),
            "text_preview": "Total expenditure and arrears clearance...",
        },
        {
            "chunk_id"   : "pdf_0010",
            "source"     : "2025-Budget-Statement.pdf",
            "type"       : "pdf",
            "pages"      : [22],
            "fused_score": 0.38,
            "full_text"  : (
                "The 2025 Budget is anchored on the theme: Restoring Macroeconomic Stability "
                "and Laying the Foundation for Economic Transformation. The overarching goal "
                "is to achieve fiscal consolidation and debt sustainability."
            ),
            "text_preview": "The 2025 Budget is anchored on the theme...",
        },
    ]

    mock_csv_chunks = [
        {
            "chunk_id"   : "csv_0005",
            "source"     : "Ghana_Election_Result.csv",
            "type"       : "csv",
            "row_start"  : 100,
            "row_end"    : 119,
            "fused_score": 0.82,
            "full_text"  : (
                "Constituency: Ablekuma Central | Region: Greater Accra | "
                "Npp Votes: 18423 | Ndc Votes: 21045 | Valid Votes: 40210 | Winner: NDC\n"
                "Constituency: Ablekuma North | Region: Greater Accra | "
                "Npp Votes: 22100 | Ndc Votes: 19800 | Valid Votes: 42800 | Winner: NPP\n"
                "Constituency: Ablekuma West | Region: Greater Accra | "
                "Npp Votes: 17900 | Ndc Votes: 20300 | Valid Votes: 39100 | Winner: NDC"
            ),
            "text_preview": "Constituency: Ablekuma Central | Region: Greater Accra...",
        },
    ]

    low_relevance_chunks = [
        {
            "chunk_id"   : "pdf_0001",
            "source"     : "2025-Budget-Statement.pdf",
            "type"       : "pdf",
            "pages"      : [1],
            "fused_score": 0.08,   # below threshold → LOW_RELEVANCE
            "full_text"  : "Table of Contents. Chapter 1: Introduction ...",
            "text_preview": "Table of Contents...",
        },
    ]

    llm         = LLMCaller()
    context_mgr = ContextWindowManager()
    runner      = PromptExperimentRunner(llm, context_mgr)

    # ── Experiment 1: Normal budget query ─────────────────────
    runner.run(
        query           = "What is Ghana's total revenue target for 2025?",
        chunks          = mock_pdf_chunks,
        failure         = None,
        experiment_label= "budget_revenue",
    )

    # ── Experiment 2: Election data query ─────────────────────
    runner.run(
        query           = "Who won in Ablekuma Central constituency?",
        chunks          = mock_csv_chunks,
        failure         = None,
        experiment_label= "election_ablekuma",
    )

    # ── Experiment 3: Failure case — low relevance ────────────
    runner.run(
        query           = "What is the population of Mars and its GDP?",
        chunks          = low_relevance_chunks,
        failure         = {
            "type"     : "LOW_RELEVANCE",
            "top_score": 0.08,
            "threshold": 0.20,
            "fix"      : "LLM instructed to say it doesn't know",
        },
        experiment_label= "out_of_scope",
    )

    runner.save_log()
    llm.save_log()
    print("\n✓ Part C complete. Logs saved to logs/")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    import os
    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: Set OPENAI_API_KEY environment variable first.")
        print("  Windows:   $env:OPENAI_API_KEY='sk-...'")
        print("  Mac/Linux: export OPENAI_API_KEY=sk-...")
    else:
        run_experiments_standalone()
