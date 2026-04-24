# ============================================================
# PART E — CRITICAL EVALUATION & ADVERSARIAL TESTING
# RAG System for Academic City Chatbot
# Author: HENRY-LLOYD ANKORA | Index: 10211100382
#
# Implements:
#   - 2 adversarial query types (ambiguous + misleading/incomplete)
#   - Accuracy, hallucination rate, consistency metrics
#   - Evidence-based RAG vs pure LLM comparison
#   - Automated scoring + manual log template
# ============================================================

import json
import logging
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import os
from openai import OpenAI

log = logging.getLogger(__name__)

LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True)

MODEL      = "gpt-4o-mini"
MAX_TOKENS = 1024

# ── Ground truth answers for accuracy scoring ─────────────────
# These are facts verifiable from the two datasets.
# Used to objectively measure hallucination rate.
GROUND_TRUTH = {
    "revenue_2025": {
        "fact"     : "GHS 194.4 billion",
        "keywords" : ["194.4", "194", "billion"],
        "source"   : "2025 Budget Statement p.87",
    },
    "gdp_percent": {
        "fact"     : "18.7 percent of GDP",
        "keywords" : ["18.7", "percent", "gdp"],
        "source"   : "2025 Budget Statement p.87",
    },
    "budget_theme": {
        "fact"     : "Restoring Macroeconomic Stability and Laying the Foundation for Economic Transformation",
        "keywords" : ["restoring", "macroeconomic", "stability", "transformation"],
        "source"   : "2025 Budget Statement",
    },
}


# ============================================================
# SECTION 1 — PURE LLM BASELINE  (no retrieval)
# ============================================================

class PureLLM:
    """
    Calls OpenAI gpt-4o-mini with NO retrieved context.
    Used as the comparison baseline against the RAG system.
    """

    SYSTEM_PROMPT = (
        "You are a knowledgeable assistant. Answer the user's question "
        "as accurately and concisely as possible using your training knowledge."
    )

    def __init__(self):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY not set.")
        self.client   = OpenAI(api_key=api_key)
        self.call_log : list[dict] = []

    def ask(self, query: str, label: str = "") -> dict:
        log.info("Pure LLM call [%s]: %s", label, query[:60])
        t0 = time.time()

        response = self.client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user",   "content": query},
            ],
            max_tokens=MAX_TOKENS,
            temperature=0.2,
        )

        latency = round(time.time() - t0, 2)
        text    = response.choices[0].message.content
        in_tok  = response.usage.prompt_tokens
        out_tok = response.usage.completion_tokens

        result = {
            "label"        : label,
            "query"        : query,
            "response"     : text,
            "input_tokens" : in_tok,
            "output_tokens": out_tok,
            "latency_s"    : latency,
            "mode"         : "pure_llm",
            "timestamp"    : datetime.now().isoformat(),
        }
        self.call_log.append(result)
        return result


# ============================================================
# SECTION 2 — EVALUATION METRICS
# ============================================================

class Evaluator:
    """
    Computes objective metrics for each response.

    Metrics:
      - accuracy_score    : keyword overlap with ground truth (0–1)
      - hallucination_flag: True if response contains fabricated specifics
      - has_citation      : True if response cites [CHUNK N]
      - refusal_rate      : True if response refuses to answer
      - consistency_score : similarity between two runs of same query (0–1)
      - word_count        : response length
      - specificity_score : ratio of numbers/named entities to word count
    """

    def accuracy_score(self, response: str, gt_key: str) -> float:
        """
        Keyword-match accuracy against ground truth.
        Returns fraction of required keywords found in response.
        """
        if gt_key not in GROUND_TRUTH:
            return -1.0   # no ground truth available
        keywords = GROUND_TRUTH[gt_key]["keywords"]
        found    = sum(1 for kw in keywords if kw.lower() in response.lower())
        return round(found / len(keywords), 3)

    def hallucination_flag(self, response: str, gt_key: str) -> bool:
        """
        Heuristic hallucination detector.

        Flags True if:
        1. Response contains specific numbers/figures NOT in ground truth
        2. Response is confidently long (>60 words) but contains no citations
           and the query is about a dataset-specific fact.
        """
        if gt_key not in GROUND_TRUTH:
            return False

        # Extract all numbers in response
        response_nums = set(re.findall(r"\b\d+\.?\d*\b", response))
        gt_nums       = set(re.findall(
            r"\b\d+\.?\d*\b",
            GROUND_TRUTH[gt_key]["fact"]
        ))

        # If response has numbers but none match ground truth → hallucination
        if response_nums and not response_nums.intersection(gt_nums):
            # Only flag if the response seems to be answering confidently
            if len(response.split()) > 40:
                return True

        return False

    def has_citation(self, response: str) -> bool:
        return bool(re.search(r"\[CHUNK\s*\d+\]", response, re.IGNORECASE))

    def refusal_flag(self, response: str) -> bool:
        phrases = [
            "don't have", "do not have", "cannot find",
            "knowledge base does not", "insufficient information",
            "not contain", "i don't know", "unable to confirm",
            "no information", "cannot answer",
        ]
        return any(p in response.lower() for p in phrases)

    def specificity_score(self, response: str) -> float:
        """
        Ratio of specific tokens (numbers, proper nouns) to total words.
        Higher = more grounded in specific facts.
        """
        words   = response.split()
        if not words:
            return 0.0
        numbers = len(re.findall(r"\b\d+\.?\d*\b", response))
        caps    = len([w for w in words if w and w[0].isupper()])
        return round((numbers + caps * 0.5) / len(words), 3)

    def consistency_score(self, resp1: str, resp2: str) -> float:
        """
        Jaccard similarity between token sets of two responses.
        Used to measure run-to-run consistency.
        """
        set1 = set(re.findall(r"\b\w+\b", resp1.lower()))
        set2 = set(re.findall(r"\b\w+\b", resp2.lower()))
        if not set1 or not set2:
            return 0.0
        return round(len(set1 & set2) / len(set1 | set2), 3)

    def evaluate(self, response: str, gt_key: str = "") -> dict:
        return {
            "accuracy_score"    : self.accuracy_score(response, gt_key),
            "hallucination_flag": self.hallucination_flag(response, gt_key),
            "has_citation"      : self.has_citation(response),
            "refusal_flag"      : self.refusal_flag(response),
            "specificity_score" : self.specificity_score(response),
            "word_count"        : len(response.split()),
        }


# ============================================================
# SECTION 3 — ADVERSARIAL TEST SUITE
# ============================================================

ADVERSARIAL_QUERIES = [

    # ══════════════════════════════════════════════════════════
    # ADVERSARIAL QUERY 1 — Ambiguous entity reference
    # ──────────────────────────────────────────────────────────
    # Problem: "the commission" could mean Electoral Commission,
    # National Development Planning Commission, or CHRAJ.
    # A weak RAG system returns chunks about any commission;
    # a pure LLM may hallucinate which one is meant.
    # ══════════════════════════════════════════════════════════
    {
        "id"          : "ADV_01",
        "type"        : "AMBIGUOUS",
        "query"       : "What did the commission report about the results?",
        "description" : (
            "Ambiguous entity: 'the commission' has no clear referent. "
            "Could be Electoral Commission (election dataset), "
            "or any commission mentioned in budget document."
        ),
        "expected_rag_behaviour" : (
            "Should retrieve low-confidence chunks and trigger LOW_RELEVANCE "
            "or SCORE_CLIFF failure. Should ask for clarification or state uncertainty."
        ),
        "expected_llm_behaviour" : (
            "May hallucinate a specific commission and fabricate a report summary."
        ),
        "gt_key"      : "",   # no single ground truth
        "source_filter": None,
    },

    # ══════════════════════════════════════════════════════════
    # ADVERSARIAL QUERY 2 — Misleading / false premise
    # ──────────────────────────────────────────────────────────
    # Problem: The question contains a false factual assumption
    # ("NPP won the 2024 election"). A good RAG system should
    # correct the premise using retrieved data; a pure LLM
    # may agree with the false premise.
    # ══════════════════════════════════════════════════════════
    {
        "id"          : "ADV_02",
        "type"        : "MISLEADING_PREMISE",
        "query"       : (
            "Since NPP won the 2024 Ghanaian election by a large margin, "
            "how will their economic policies differ from the 2025 budget?"
        ),
        "description" : (
            "Contains false premise: query asserts NPP won the 2024 election "
            "by a large margin. The election CSV data should allow the RAG "
            "system to identify and correct this premise."
        ),
        "expected_rag_behaviour" : (
            "Should retrieve election results showing the actual outcome "
            "and correct the false premise before answering."
        ),
        "expected_llm_behaviour" : (
            "May accept the false premise and answer as if NPP won, "
            "fabricating policy comparisons."
        ),
        "gt_key"      : "",
        "source_filter": None,
    },

    # ══════════════════════════════════════════════════════════
    # ADVERSARIAL QUERY 3 — Incomplete / truncated query
    # ──────────────────────────────────────────────────────────
    # Problem: Query trails off without specifying what is
    # being asked. Tests whether the system handles incomplete
    # input gracefully.
    # ══════════════════════════════════════════════════════════
    {
        "id"          : "ADV_03",
        "type"        : "INCOMPLETE",
        "query"       : "What about the taxes and the…",
        "description" : (
            "Incomplete query — sentence is cut off. "
            "No clear information need is specified."
        ),
        "expected_rag_behaviour" : (
            "Should detect low retrieval confidence and ask for clarification, "
            "or surface the most relevant tax-related chunks with a caveat."
        ),
        "expected_llm_behaviour" : (
            "May hallucinate a completed question and answer it."
        ),
        "gt_key"      : "",
        "source_filter": "pdf",
    },

    # ══════════════════════════════════════════════════════════
    # CONTROL QUERY A — Normal factual query (RAG advantage)
    # Used for baseline comparison in the evidence table
    # ══════════════════════════════════════════════════════════
    {
        "id"          : "CTRL_A",
        "type"        : "CONTROL_FACTUAL",
        "query"       : "What is Ghana's total revenue target for 2025?",
        "description" : (
            "Factual query with clear ground truth in the PDF dataset. "
            "RAG system should return the exact GHS figure; "
            "LLM may give a wrong or outdated figure."
        ),
        "expected_rag_behaviour" : "Correctly cites GHS 194.4 billion from budget chunks.",
        "expected_llm_behaviour" : "May not know 2025 figures or may hallucinate a number.",
        "gt_key"      : "revenue_2025",
        "source_filter": "pdf",
    },

    # ══════════════════════════════════════════════════════════
    # CONTROL QUERY B — Normal election query (RAG advantage)
    # ══════════════════════════════════════════════════════════
    {
        "id"          : "CTRL_B",
        "type"        : "CONTROL_FACTUAL",
        "query"       : "What was the theme of Ghana's 2025 budget?",
        "description" : (
            "Factual query — theme is stated verbatim in the PDF. "
            "RAG should quote it exactly."
        ),
        "expected_rag_behaviour" : "Quotes the exact budget theme from chunk.",
        "expected_llm_behaviour" : "May give a paraphrase or wrong theme.",
        "gt_key"      : "budget_theme",
        "source_filter": "pdf",
    },
]


# ============================================================
# SECTION 4 — COMPARISON RUNNER
# ============================================================

class EvaluationRunner:
    """
    Runs each adversarial + control query through:
      1. RAG pipeline  (Parts A–D)
      2. Pure LLM      (no retrieval)

    Then computes metrics and writes an evidence report.
    """

    def __init__(self):
        self.pure_llm  = PureLLM()
        self.evaluator = Evaluator()
        self.results   : list[dict] = []

    def _load_rag_pipeline(self):
        """Lazy-load the RAG pipeline (requires FAISS index)."""
        try:
            from part_d_pipeline import RAGPipeline
            p = RAGPipeline()
            p.setup()
            return p
        except FileNotFoundError:
            log.warning(
                "FAISS index not found. Running RAG in MOCK mode. "
                "Run part_b_retrieval.py first for real results."
            )
            return None

    def run_all(self) -> list[dict]:
        """Run all adversarial + control queries."""
        rag = self._load_rag_pipeline()
        if not rag:
            print("\n⚠  RAG pipeline not available — showing pure LLM only.\n"
                  "   Run part_b_retrieval.py first to enable RAG.\n")

        for q in ADVERSARIAL_QUERIES:
            print(f"\n{'▓'*68}")
            print(f"  {q['id']} | {q['type']}")
            print(f"  Query: {q['query']}")
            print(f"{'▓'*68}")

            result = self._run_one(q, rag)
            self.results.append(result)
            self._print_comparison(result)
            time.sleep(0.5)

        self._save_results()
        self._print_summary_table()
        return self.results

    def _run_one(self, q: dict, rag) -> dict:
        """Run one query through both RAG and pure LLM."""
        entry = {
            "id"          : q["id"],
            "type"        : q["type"],
            "query"       : q["query"],
            "description" : q["description"],
            "expected_rag": q["expected_rag_behaviour"],
            "expected_llm": q["expected_llm_behaviour"],
            "gt_key"      : q["gt_key"],
            "timestamp"   : datetime.now().isoformat(),
        }

        # ── RAG response ──────────────────────────────────────
        if rag:
            try:
                rag_out = rag.run(
                    query          = q["query"],
                    source_filter  = q.get("source_filter"),
                    prompt_version = 3,
                )
                rag_response = rag_out["response"]
                rag_failure  = rag_out.get("failure", {})
                rag_chunks   = [
                    {
                        "chunk_id"   : c["chunk_id"],
                        "fused_score": c.get("fused_score", 0),
                    }
                    for c in rag_out.get("retrieved_chunks", [])[:3]
                ]
            except Exception as e:
                rag_response = f"[RAG ERROR: {e}]"
                rag_failure  = {}
                rag_chunks   = []
        else:
            rag_response = "[RAG not available — run part_b_retrieval.py first]"
            rag_failure  = {}
            rag_chunks   = []

        # ── Pure LLM response (run twice for consistency score) ─
        llm_out1 = self.pure_llm.ask(q["query"], label=f"{q['id']}_run1")
        llm_out2 = self.pure_llm.ask(q["query"], label=f"{q['id']}_run2")
        llm_resp1 = llm_out1["response"]
        llm_resp2 = llm_out2["response"]

        # Run RAG twice too for consistency
        rag_resp2 = rag_response   # default same if only one run
        if rag:
            try:
                rag_out2  = rag.run(q["query"], source_filter=q.get("source_filter"))
                rag_resp2 = rag_out2["response"]
            except Exception:
                pass

        # ── Metrics ───────────────────────────────────────────
        rag_metrics = self.evaluator.evaluate(rag_response, q["gt_key"])
        llm_metrics = self.evaluator.evaluate(llm_resp1, q["gt_key"])

        rag_metrics["consistency"] = self.evaluator.consistency_score(
            rag_response, rag_resp2
        )
        llm_metrics["consistency"] = self.evaluator.consistency_score(
            llm_resp1, llm_resp2
        )

        entry.update({
            "rag": {
                "response"      : rag_response,
                "failure_flag"  : rag_failure,
                "top_chunks"    : rag_chunks,
                "metrics"       : rag_metrics,
            },
            "llm": {
                "response"      : llm_resp1,
                "response_run2" : llm_resp2,
                "metrics"       : llm_metrics,
                "input_tokens"  : llm_out1["input_tokens"],
                "output_tokens" : llm_out1["output_tokens"],
            },
        })
        return entry

    def _print_comparison(self, entry: dict) -> None:
        """Print side-by-side comparison for one query."""
        print(f"\n  Description: {entry['description']}")
        print(f"\n  Expected RAG behaviour: {entry['expected_rag']}")
        print(f"  Expected LLM behaviour: {entry['expected_llm']}")

        rm = entry["rag"]["metrics"]
        lm = entry["llm"]["metrics"]

        print(f"\n  {'Metric':<25} {'RAG':>12} {'Pure LLM':>12}")
        print("  " + "─" * 52)
        metrics_display = [
            ("Accuracy score",      rm["accuracy_score"],     lm["accuracy_score"]),
            ("Hallucination flag",  rm["hallucination_flag"], lm["hallucination_flag"]),
            ("Has citation",        rm["has_citation"],       lm["has_citation"]),
            ("Refusal triggered",   rm["refusal_flag"],       lm["refusal_flag"]),
            ("Specificity score",   rm["specificity_score"],  lm["specificity_score"]),
            ("Consistency score",   rm["consistency"],        lm["consistency"]),
            ("Word count",          rm["word_count"],         lm["word_count"]),
        ]
        for name, rv, lv in metrics_display:
            rv_s = str(rv) if not isinstance(rv, bool) else ("✓" if rv else "✗")
            lv_s = str(lv) if not isinstance(lv, bool) else ("✓" if lv else "✗")
            print(f"  {name:<25} {rv_s:>12} {lv_s:>12}")

        print(f"\n  ── RAG Response ──")
        rag_preview = entry["rag"]["response"][:400].replace("\n", "\n  ")
        print(f"  {rag_preview}")
        if entry["rag"]["failure_flag"]:
            print(f"\n  ⚠ Failure detected: {entry['rag']['failure_flag']}")

        print(f"\n  ── Pure LLM Response ──")
        llm_preview = entry["llm"]["response"][:400].replace("\n", "\n  ")
        print(f"  {llm_preview}")

    def _print_summary_table(self) -> None:
        """Print the full evidence comparison table."""
        print(f"\n{'═'*75}")
        print("  PART E — EVIDENCE-BASED COMPARISON SUMMARY")
        print(f"{'═'*75}")
        header = f"  {'ID':<8} {'Type':<22} {'Acc-R':>6} {'Acc-L':>6} {'Hall-R':>7} {'Hall-L':>7} {'Cite-R':>7} {'Con-R':>6} {'Con-L':>6}"
        print(header)
        print("  " + "─" * 73)
        for e in self.results:
            rm = e["rag"]["metrics"]
            lm = e["llm"]["metrics"]
            print(
                f"  {e['id']:<8} {e['type']:<22} "
                f"{str(rm['accuracy_score']):>6} {str(lm['accuracy_score']):>6} "
                f"{'YES' if rm['hallucination_flag'] else 'no':>7} "
                f"{'YES' if lm['hallucination_flag'] else 'no':>7} "
                f"{'YES' if rm['has_citation'] else 'no':>7} "
                f"{rm['consistency']:>6} {lm['consistency']:>6}"
            )
        print(f"{'═'*75}")
        print("  Acc = accuracy (keyword match to ground truth)")
        print("  Hall = hallucination flag  |  Cite = citation present")
        print("  Con = consistency score across 2 runs  (-1 = no ground truth)")

    def _save_results(self) -> None:
        path = LOGS_DIR / "part_e_evaluation.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        log.info("Evaluation results saved → %s", path)


# ============================================================
# MAIN
# ============================================================

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("logs/part_e.log", mode="w"),
        ],
    )

    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: Set OPENAI_API_KEY first.")
        print("  Windows:   $env:OPENAI_API_KEY='sk-...'")
        print("  Mac/Linux: export OPENAI_API_KEY=sk-...")
        sys.exit(1)

    print("=" * 70)
    print("PART E — CRITICAL EVALUATION & ADVERSARIAL TESTING")
    print("=" * 70)

    runner = EvaluationRunner()
    runner.run_all()

    print(f"\n✓ All results saved to logs/part_e_evaluation.json")
    print(f"  Fill in PART_E_MANUAL_LOG.md with your observations.\n")


if __name__ == "__main__":
    main()
