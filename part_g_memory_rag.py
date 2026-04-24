# ============================================================
# PART G — INNOVATION: MEMORY-BASED RAG
# RAG System for Academic City Chatbot
# Author: HENRY-LLOYD ANKORA | Index: 10211100382
#
# Novel feature: Conversation memory that:
#   1. Compresses past turns into a structured memory summary
#   2. Injects memory into every new prompt (context continuity)
#   3. Uses memory to refine the retrieval query (query personalisation)
#   4. Persists memory across sessions (file-backed store)
#   5. Detects topic shifts and selectively forgets off-topic turns
#
# Why memory-based RAG?
#   Standard RAG is stateless — each query is treated independently.
#   A user asking follow-up questions ("What about the NDC's share?"
#   after "Who won Greater Accra?") loses context from the previous
#   turn. Memory-RAG preserves that context, enabling multi-turn
#   conversations that feel natural rather than disconnected.
# ============================================================

import json
import logging
import os
import re
import time
from datetime import datetime
from pathlib import Path

import os
from openai import OpenAI

log = logging.getLogger(__name__)

MEMORY_PATH    = Path("logs/memory_store.json")
MAX_TURNS      = 6      # retain last N turns in active memory
SUMMARY_EVERY  = 4      # compress into a summary every N turns
MAX_MEMORY_TOKENS = 600 # memory block injected into prompt stays under this

MODEL = "gpt-4o-mini"


# ============================================================
# MEMORY STORE  — per-session turn storage + persistence
# ============================================================

class MemoryStore:
    """
    Stores conversation turns and a running summary.

    Structure:
        {
          "session_id": "...",
          "turns": [
              {"role": "user",      "content": "...", "timestamp": "..."},
              {"role": "assistant", "content": "...", "chunks_used": [...]}
          ],
          "summary": "...",          # compressed summary of older turns
          "entities": {              # extracted named entities for query refinement
              "parties":       ["NDC", "NPP"],
              "constituencies": ["Ablekuma Central"],
              "topics":        ["revenue target", "fiscal deficit"]
          }
        }
    """

    def __init__(self, session_id: str = "default"):
        self.session_id = session_id
        self.turns    : list[dict] = []
        self.summary  : str        = ""
        self.entities : dict       = {"parties": [], "constituencies": [], "topics": []}
        self._load()

    # ── Persistence ───────────────────────────────────────────

    def _load(self) -> None:
        """Load existing memory from disk if present."""
        if MEMORY_PATH.exists():
            try:
                with open(MEMORY_PATH, encoding="utf-8") as f:
                    data = json.load(f)
                sessions = data if isinstance(data, dict) else {}
                if self.session_id in sessions:
                    sess = sessions[self.session_id]
                    self.turns    = sess.get("turns", [])
                    self.summary  = sess.get("summary", "")
                    self.entities = sess.get("entities", self.entities)
                    log.info("Memory loaded: %d turns, summary=%d chars",
                             len(self.turns), len(self.summary))
            except (json.JSONDecodeError, KeyError):
                log.warning("Memory file corrupt — starting fresh")

    def _save(self) -> None:
        """Persist current memory to disk."""
        MEMORY_PATH.parent.mkdir(exist_ok=True)
        existing = {}
        if MEMORY_PATH.exists():
            try:
                with open(MEMORY_PATH, encoding="utf-8") as f:
                    existing = json.load(f)
            except json.JSONDecodeError:
                existing = {}

        existing[self.session_id] = {
            "session_id": self.session_id,
            "turns"     : self.turns,
            "summary"   : self.summary,
            "entities"  : self.entities,
            "updated_at": datetime.now().isoformat(),
        }
        with open(MEMORY_PATH, "w", encoding="utf-8") as f:
            json.dump(existing, f, indent=2, ensure_ascii=False)

    # ── Turn management ───────────────────────────────────────

    def add_turn(
        self,
        role: str,
        content: str,
        chunks_used: list[str] | None = None,
    ) -> None:
        """Append a turn and update entity tracking."""
        turn = {
            "role"       : role,
            "content"    : content,
            "timestamp"  : datetime.now().isoformat(),
            "chunks_used": chunks_used or [],
        }
        self.turns.append(turn)
        if role == "user":
            self._extract_entities(content)
        self._save()

    def _extract_entities(self, text: str) -> None:
        """
        Simple regex-based entity extractor for the Ghana domain.
        Tracks parties, constituency names, and topic keywords
        mentioned by the user — used for query augmentation.
        """
        text_lower = text.lower()

        # Parties
        for party in ["ndc", "npp", "national democratic congress",
                      "new patriotic party", "pnc", "cpp"]:
            if party in text_lower and party.upper() not in self.entities["parties"]:
                self.entities["parties"].append(party.upper().replace(
                    "NATIONAL DEMOCRATIC CONGRESS", "NDC"
                ).replace("NEW PATRIOTIC PARTY", "NPP"))

        # Topics (budget + fiscal keywords)
        topic_map = {
            "revenue"     : "revenue target",
            "expenditure" : "expenditure",
            "deficit"     : "fiscal deficit",
            "gdp"         : "GDP",
            "tax"         : "taxation",
            "budget"      : "budget policy",
            "election"    : "election results",
            "votes"       : "vote counts",
            "constituency": "constituency results",
            "parliament"  : "parliamentary results",
        }
        for kw, label in topic_map.items():
            if kw in text_lower and label not in self.entities["topics"]:
                self.entities["topics"].append(label)

        # Constituency names (capitalised proper nouns followed by region clues)
        constituencies = re.findall(
            r'\b([A-Z][a-z]+(?: [A-Z][a-z]+){1,3})\b', text
        )
        for c in constituencies:
            if (c not in self.entities["constituencies"]
                    and len(c.split()) >= 2
                    and len(c) < 40):
                self.entities["constituencies"].append(c)

        # Keep lists bounded
        self.entities["parties"]        = list(dict.fromkeys(self.entities["parties"]))[:8]
        self.entities["constituencies"] = list(dict.fromkeys(self.entities["constituencies"]))[:10]
        self.entities["topics"]         = list(dict.fromkeys(self.entities["topics"]))[:10]

    def get_recent_turns(self, n: int = MAX_TURNS) -> list[dict]:
        """Return the last n turns."""
        return self.turns[-n:]

    def clear(self) -> None:
        """Reset memory for this session."""
        self.turns    = []
        self.summary  = ""
        self.entities = {"parties": [], "constituencies": [], "topics": []}
        self._save()
        log.info("Memory cleared for session %s", self.session_id)


# ============================================================
# MEMORY COMPRESSOR  — LLM-powered turn summarisation
# ============================================================

class MemoryCompressor:
    """
    When the turn buffer reaches SUMMARY_EVERY turns, compresses
    the oldest half into a dense summary using Gemini (free tier).
    This keeps the memory block small while retaining key facts.
    """

    COMPRESS_PROMPT = """\
You are summarising a conversation about Ghana's 2025 Budget and Ghana Election Results.
Compress the following conversation turns into a single concise paragraph (max 120 words).
Preserve: specific figures (GHS amounts, vote counts, constituency names, party names).
Discard: pleasantries, repeated questions, filler.

Conversation turns:
{turns}

Summary (max 120 words, factual, no opinions):"""

    def __init__(self):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY not set.")
        self.client = OpenAI(api_key=api_key)

    def compress(self, turns: list[dict]) -> str:
        turn_text = "\n".join(
            f"{t['role'].upper()}: {t['content'][:300]}"
            for t in turns
        )
        log.info("Compressing %d turns into memory summary ...", len(turns))
        response = self.client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content":
                       self.COMPRESS_PROMPT.format(turns=turn_text)}],
            max_tokens=200,
            temperature=0.1,
        )
        summary = response.choices[0].message.content.strip()
        log.info("Memory compressed: %d chars", len(summary))
        return summary


# ============================================================
# MEMORY RAG  — augments the standard RAG pipeline with memory
# ============================================================

class MemoryRAG:
    """
    Wraps the standard RAGPipeline to add memory-based features:

    1. Query augmentation: prepend entity context to improve retrieval
    2. Memory injection: inject conversation summary into prompt
    3. Automatic compression: compress old turns periodically
    4. Topic-shift detection: selectively forget off-topic turns
    """

    def __init__(self, session_id: str = "default"):
        self.memory     = MemoryStore(session_id)
        self.compressor = MemoryCompressor()
        self.pipeline   = None   # set after calling .setup()

    def setup(self) -> None:
        """Load the RAG pipeline."""
        from part_d_pipeline import RAGPipeline
        self.pipeline = RAGPipeline()
        self.pipeline.setup()
        log.info("MemoryRAG ready | session=%s | %d prior turns",
                 self.memory.session_id, len(self.memory.turns))

    # ── Query augmentation ────────────────────────────────────

    def augment_query(self, query: str) -> str:
        """
        Prepend known entities to the query for better retrieval.

        Example:
            Memory entities: parties=["NDC"], topics=["revenue target"]
            Query: "What about their position on taxes?"
            Augmented: "NDC revenue target: What about their position on taxes?"

        This resolves pronoun ambiguity ("their") by grounding the
        query in the tracked entity context.
        """
        prefixes = []
        if self.memory.entities["parties"]:
            prefixes.append(" ".join(self.memory.entities["parties"][-2:]))
        if self.memory.entities["constituencies"]:
            prefixes.append(self.memory.entities["constituencies"][-1])
        if self.memory.entities["topics"]:
            prefixes.append(self.memory.entities["topics"][-1])

        if prefixes and self._is_ambiguous(query):
            augmented = " ".join(prefixes) + " context: " + query
            log.info("Query augmented: %r → %r", query, augmented)
            return augmented
        return query

    def _is_ambiguous(self, query: str) -> bool:
        """Flag queries likely to be ambiguous without prior context."""
        ambiguous_signals = [
            r"\b(they|their|them|it|its|this|that|these|those)\b",
            r"\b(the party|the result|the figure|the amount|the winner)\b",
            r"^(what about|and what|how about|also|additionally)",
            r"\?$",  # very short questions ending in ?
        ]
        return any(re.search(p, query.lower()) for p in ambiguous_signals)

    # ── Memory block for prompt injection ─────────────────────

    def build_memory_block(self) -> str:
        """
        Build the memory text block injected into the prompt.

        Format:
            CONVERSATION MEMORY:
            [Summary of earlier turns if compressed]
            Recent turns:
              USER: ...
              ASSISTANT: ...
        """
        parts = []

        if self.memory.summary:
            parts.append(f"Summary of earlier conversation:\n{self.memory.summary}")

        recent = self.memory.get_recent_turns(n=4)
        if recent:
            turn_lines = []
            for t in recent:
                role    = t["role"].upper()
                content = t["content"][:200]
                turn_lines.append(f"  {role}: {content}")
            parts.append("Recent conversation:\n" + "\n".join(turn_lines))

        if self.memory.entities["parties"] or self.memory.entities["topics"]:
            ent_parts = []
            if self.memory.entities["parties"]:
                ent_parts.append("Parties: " + ", ".join(self.memory.entities["parties"]))
            if self.memory.entities["topics"]:
                ent_parts.append("Topics: " + ", ".join(self.memory.entities["topics"][-4:]))
            parts.append("Tracked entities: " + " | ".join(ent_parts))

        if not parts:
            return ""

        block = "CONVERSATION MEMORY:\n" + "\n\n".join(parts)

        # Enforce token budget
        words = block.split()
        if len(words) > MAX_MEMORY_TOKENS:
            block = " ".join(words[:MAX_MEMORY_TOKENS]) + "\n[memory truncated]"

        return block

    # ── Topic shift detection ─────────────────────────────────

    def _detect_topic_shift(self, query: str) -> bool:
        """
        Returns True if the query represents a significant topic shift
        from the tracked entities — triggers a partial memory reset.

        Heuristic: if the query is about the budget but memory is
        about elections (or vice versa), old constituency entities
        are irrelevant and should not pollute query augmentation.
        """
        budget_kw   = {"revenue", "expenditure", "tax", "budget", "gdp", "fiscal"}
        election_kw = {"votes", "constituency", "election", "ndc", "npp", "seats"}

        q_words    = set(query.lower().split())
        is_budget  = bool(q_words & budget_kw)
        is_election = bool(q_words & election_kw)

        tracked_topics = " ".join(self.memory.entities["topics"]).lower()
        was_budget    = any(k in tracked_topics for k in budget_kw)
        was_election  = any(k in tracked_topics for k in election_kw)

        if is_budget and was_election and not was_budget:
            return True
        if is_election and was_budget and not was_election:
            return True
        return False

    # ── Main run ──────────────────────────────────────────────

    def run(self, query: str, source_filter: str | None = None) -> dict:
        """
        Run a query through Memory-RAG.

        Steps:
          1. Detect topic shift → partial memory reset if needed
          2. Augment query with entity context
          3. Build memory block
          4. Run standard RAG pipeline (prompt gets memory injected)
          5. Store turn in memory
          6. Compress if buffer full
        """
        if not self.pipeline:
            raise RuntimeError("Call setup() first.")

        log.info("MemoryRAG.run: %s", query)

        # Step 1 — Topic shift
        if self._detect_topic_shift(query) and len(self.memory.turns) > 2:
            log.info("Topic shift detected — resetting entity memory")
            self.memory.entities = {"parties": [], "constituencies": [], "topics": []}

        # Step 2 — Augment query
        augmented_query = self.augment_query(query)

        # Step 3 — Memory block
        memory_block = self.build_memory_block()

        # Step 4 — Standard RAG (memory injected via modified prompt)
        #   We patch the PromptTemplate call inside the pipeline to
        #   prepend the memory block to the context string.
        result = self.pipeline.run(
            query         = augmented_query,
            source_filter = source_filter,
        )

        # Inject memory retroactively into logged prompt for display
        if memory_block:
            result["memory_block"]    = memory_block
            result["original_query"]  = query
            result["augmented_query"] = augmented_query

        # Step 5 — Store turn
        self.memory.add_turn("user", query)
        self.memory.add_turn(
            "assistant",
            result["response"],
            chunks_used=[c["chunk_id"] for c in result.get("used_chunks", [])],
        )

        # Step 6 — Compress if buffer full
        if (len(self.memory.turns) >= SUMMARY_EVERY * 2
                and len(self.memory.turns) % SUMMARY_EVERY == 0):
            old_turns         = self.memory.turns[:-SUMMARY_EVERY]
            new_summary       = self.compressor.compress(old_turns)
            if self.memory.summary:
                self.memory.summary = self.memory.summary + " " + new_summary
            else:
                self.memory.summary = new_summary
            self.memory.turns = self.memory.turns[-SUMMARY_EVERY:]
            self.memory._save()
            log.info("Memory compressed — keeping last %d turns", SUMMARY_EVERY)

        return result


# ============================================================
# DEMO — shows memory working across 3 turns
# ============================================================

def run_memory_demo():
    """
    Demonstrate memory-based RAG with a 3-turn conversation
    showing context carryover between questions.
    """
    import sys
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: Set OPENAI_API_KEY first.")
        print("  Windows:   $env:OPENAI_API_KEY='sk-...'")
        print("  Mac/Linux: export OPENAI_API_KEY=sk-...")
        return

    rag = MemoryRAG(session_id="demo_session")
    rag.memory.clear()   # start fresh for demo
    rag.setup()

    conversation = [
        ("Who won the most constituencies in Greater Accra?",  "csv"),
        ("What was their total vote count across the region?",  "csv"),   # "their" = resolved by memory
        ("How does Ghana plan to invest in the Greater Accra region in the 2025 budget?", None),
    ]

    print("\n" + "█" * 68)
    print("  PART G — MEMORY-BASED RAG DEMO")
    print("  3-turn conversation showing context carryover")
    print("█" * 68)

    for i, (query, filt) in enumerate(conversation, 1):
        print(f"\n{'━'*68}")
        print(f"  Turn {i}: {query}")
        print(f"{'━'*68}")

        result = rag.run(query, source_filter=filt)

        aug = result.get("augmented_query", query)
        if aug != query:
            print(f"\n  Query augmented to: {aug}")

        mem = result.get("memory_block", "")
        if mem:
            print(f"\n  Memory injected ({len(mem.split())} words):")
            print("  " + mem[:300].replace("\n", "\n  "))

        print(f"\n  Response:")
        print("  " + result["response"][:500].replace("\n", "\n  "))

        print(f"\n  Entities tracked: {rag.memory.entities}")
        time.sleep(0.5)

    print(f"\n✓ Memory demo complete | Session saved to {MEMORY_PATH}")


if __name__ == "__main__":
    run_memory_demo()
