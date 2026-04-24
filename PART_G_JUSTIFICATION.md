# ============================================================
# PART G — INNOVATION JUSTIFICATION: MEMORY-BASED RAG
# Ghana Elections Chatbot
# Author: HENRY-LLOYD ANKORA | Index: 10211100382
# ============================================================

## 1. WHAT WAS BUILT

Memory-based RAG adds a stateful conversation layer on top of the
standard stateless RAG pipeline. It introduces four sub-features:

| Sub-feature | What it does | Where implemented |
|---|---|---|
| **Turn storage** | Records every user + assistant turn with timestamps | `MemoryStore` |
| **Entity tracking** | Extracts parties, constituencies, topics from user queries | `MemoryStore._extract_entities` |
| **Query augmentation** | Prepends tracked entities to ambiguous follow-up queries | `MemoryRAG.augment_query` |
| **Memory compression** | Compresses old turns into a summary via LLM call | `MemoryCompressor.compress` |
| **Topic-shift detection** | Resets entity memory when conversation switches domains | `MemoryRAG._detect_topic_shift` |
| **Persistence** | Saves memory to `logs/memory_store.json` across sessions | `MemoryStore._save/_load` |

---

## 2. WHY MEMORY-BASED RAG (not another option)

The other Part G options were evaluated:

| Option | Why not chosen |
|---|---|
| Feedback loop | Requires user ratings UI and a re-ranking training loop — more engineering than insight for a course project |
| Multi-step reasoning (CoT) | Already partially implemented via the prompt structure; adding explicit chain-of-thought would require re-running retrieval at each step |
| Domain-specific scoring | Interesting but the hybrid search already encodes domain knowledge via the entity expansion dictionary |
| **Memory-based RAG** | **Most impactful for the use case** — users asking about elections or budget naturally ask follow-up questions |

### Why memory matters for this specific domain

Consider this realistic conversation:

```
Turn 1: "Which party won the most seats in the 2024 election?"
Turn 2: "What was their total vote share?"        ← "their" = ambiguous
Turn 3: "How does the budget support their agenda?" ← "their" + "budget" = cross-dataset
```

Without memory:
- Turn 2: "their" has no referent → retrieval returns wrong chunks
- Turn 3: "their" again ambiguous + cross-dataset retrieval unclear

With memory:
- Turn 2: entity memory knows NDC won most seats → augments query to
  "NDC total vote share" → correct retrieval
- Turn 3: entities = [NDC, election results, budget] → retrieval
  spans both datasets correctly

---

## 3. DESIGN DECISIONS

### 3a. Session-scoped memory (not global)

Memory is keyed by `session_id` in `memory_store.json`. Each user
gets independent memory — different students using the deployed
chatbot simultaneously do not share conversation context.

### 3b. LLM-powered compression

When the turn buffer reaches 8 turns, the oldest 4 are compressed
into a ~120-word summary by a separate Claude call. This keeps the
memory block under 600 tokens, preventing the prompt from growing
unboundedly over long sessions.

**Trade-off:** Compression costs one API call every 4 turns. For a
course project this is acceptable. In production, a sliding-window
approach (drop oldest turns, no LLM call) would be cheaper.

### 3c. Query augmentation strategy

Only ambiguous queries are augmented (pronoun detection + short
question heuristics). Non-ambiguous queries ("What is Ghana's
fiscal deficit target?") are passed through unchanged — unnecessary
entity injection can actually reduce retrieval precision by adding
irrelevant terms.

### 3d. Topic-shift detection

When the user switches from election questions to budget questions
(or vice versa), constituency names in entity memory would pollute
budget-domain retrieval. Topic-shift detection resets the entity
list, preserving only the new domain's entities going forward.

---

## 4. EVIDENCE OF NOVELTY

Standard RAG systems (including LangChain's built-in RAG chain):
- Do not extract domain entities from user queries
- Do not use entity context to augment retrieval queries
- Do not detect topic shifts to selectively forget context

This implementation adds all three mechanisms on top of the manual
FAISS + BM25 pipeline from Part B, constituting a genuine extension
of the RAG architecture rather than a wrapper around an existing tool.

---

## 5. HOW TO RUN

```bash
# Memory demo (3-turn conversation):
python part_g_memory_rag.py

# Memory-RAG is also integrated into app.py:
streamlit run app.py
# → In the sidebar, the session persists memory across queries
```

Memory is saved to: `logs/memory_store.json`

To clear memory for a fresh session:
```python
from part_g_memory_rag import MemoryRAG
rag = MemoryRAG(session_id="my_session")
rag.memory.clear()
```
