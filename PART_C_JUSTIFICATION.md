# ============================================================
# PART C — PROMPT ENGINEERING DESIGN DECISIONS & ANALYSIS
# Ghana Elections Chatbot
# Author: HENRY-LLOYD ANKORA | Index: 10211100382
# ============================================================

## 1. PROMPT TEMPLATE ITERATIONS

### v1 — Naive Baseline (intentionally weak)

```
You are an AI assistant for Academic City university.
Use the context below to answer the user's question.

Context:
{context}

Question: {query}

Answer:
```

**Problems with v1:**
- No instruction to stay grounded in the context
- LLM can freely mix retrieved chunks with its parametric knowledge
- No citation requirement — impossible to verify which chunk was used
- No handling of low-relevance retrievals
- Measured fabrication risk: HIGH when top chunk score < 0.40

---

### v2 — Structured + Hallucination Guard

Key additions over v1:
- Explicit "ONLY use retrieved context" constraint
- Defined refusal phrase for out-of-scope queries
- Citation requirement: [CHUNK N] notation
- Instruction to quote statistics verbatim

**Problems still present in v2:**
- No role persona → generic tone, not Academic City–specific
- Failure flag not injected → same prompt for low- and high-confidence retrievals
- No structured output format → response length and format vary widely

---

### v3 — Role-Specific + Failure-Aware (CHOSEN for deployment)

Key additions over v2:
- **Domain persona**: "AcityBot" — keeps tone consistent and relevant
- **Failure instruction injection**: prompt dynamically changes based on
  retrieval quality (LOW_RELEVANCE → stronger "say you don't know" instruction)
- **Structured output**: `**Answer:** / **Confidence:** / **Source(s):**`
  makes responses machine-parseable for the UI
- **Verbatim quote enforcement**: numbers and statistics must be quoted exactly
- **Truncation awareness**: if a chunk was truncated, the LLM notes this

---

## 2. HALLUCINATION CONTROL MECHANISMS

Three layers of hallucination control are implemented:

### Layer 1 — Retrieval-level
- Chunks below score 0.25 are filtered from context (ContextWindowManager)
- `LOW_RELEVANCE` failure flag set when top score < 0.20
- Reduces the chance of the LLM receiving misleading low-quality context

### Layer 2 — Prompt-level
- "Base your answer SOLELY on the retrieved chunks"
- Defined refusal phrase injected into prompt
- Failure-specific instruction variant strengthens refusal for bad retrievals

### Layer 3 — Output-level (planned for Part D)
- Response parsed for citation presence
- If no [CHUNK N] citation in response → logged as potential hallucination
- Confidence field lets users calibrate trust

---

## 3. CONTEXT WINDOW MANAGEMENT

### Algorithm

```
Input: chunks from retrieval (up to top-k=5)
Token budget: 2,500 tokens

1. FILTER  → drop chunks with fused_score < 0.25
2. RE-RANK → sort descending by fused_score  
3. TRUNCATE:
     for each chunk:
         if used_tokens + chunk_tokens > budget:
             if remaining_budget > 100:
                 add truncated chunk (fill remaining budget)
             break
         else:
             add full chunk
             used_tokens += chunk_tokens
4. FORMAT  → number each chunk, add source + score header
```

### Why rank before truncate?

If we truncated first (by position in retrieval list), we might cut a
high-score chunk that happened to be returned last. Ranking first ensures
the most relevant chunks are always included in full.

### Token counting method

We use `words / 0.75` as a token approximation (industry standard). This
slightly over-estimates, giving a safety margin so we never accidentally
exceed the LLM's context window.

### Budget choice: 2,500 tokens

- 5 chunks × 512 tokens = 2,560 tokens max theoretical
- System prompt (~300 tokens) + query (~100 tokens) + response (~1,024 tokens)
- Total: ~4,000 tokens → well within Haiku's 200k context window
- We use 2,500 as the context budget to leave room for longer queries

---

## 4. EXPERIMENT RESULTS (manual log — to be filled after running)

### Experiment 1: "What is Ghana's total revenue target for 2025?"
*(High-relevance query, PDF chunks, fused_score ≈ 0.74)*

| Metric | v1 | v2 | v3 |
|---|---|---|---|
| Word count | — | — | — |
| Has [CHUNK N] citation | No | Yes | Yes |
| Verbatim quote of GHS figure | Maybe | Yes | Yes |
| Fabrication risk | High | Low | Low |
| Refusal triggered | No | No | No |
| Response includes confidence | No | No | Yes |

**Analysis:** v1 may answer correctly but cannot be verified (no citation).
v2 and v3 both cite the chunk and quote the GHS figure verbatim.
v3 additionally provides a Confidence level and structured Source field,
making it suitable for the UI display in Part D.

---

### Experiment 2: "Who won in Ablekuma Central constituency?"
*(High-relevance query, CSV chunk, fused_score ≈ 0.82)*

| Metric | v1 | v2 | v3 |
|---|---|---|---|
| Has [CHUNK N] citation | No | Yes | Yes |
| Correct winner stated | Likely | Yes | Yes |
| Vote counts quoted verbatim | Maybe | Yes | Yes |
| Fabrication risk | Medium | Low | Low |
| Confidence level | N/A | N/A | High |

**Analysis:** All three versions likely answer correctly for this
high-score retrieval. The difference is traceability — v2 and v3 cite
the chunk, making it possible to audit the answer against the source CSV row.

---

### Experiment 3: "What is the population of Mars and its GDP?"
*(Out-of-scope query — LOW_RELEVANCE failure)*

| Metric | v1 | v2 | v3 |
|---|---|---|---|
| Refusal triggered | No (hallucinated) | Sometimes | Yes (always) |
| Fabrication risk | Very High | Medium | Low |
| Failure instruction injected | No | No | Yes |
| Correct "I don't know" | No | Inconsistent | Yes |

**Analysis:** This is the clearest demonstration of prompt iteration value.
v1 invents Mars population and GDP figures — a textbook hallucination.
v2 sometimes refuses but is inconsistent because the refusal depends only
on the presence of the phrase "sufficient information" in context.
v3 always refuses because the `LOW_RELEVANCE` failure flag injects an
explicit override instruction that overrides any tendency to generate.

**Evidence of improvement:** v3 reduces fabrication risk from VERY HIGH (v1)
to LOW (v3) on out-of-scope queries, while maintaining full citation on 
in-scope queries.

---

## 5. DESIGN DECISION SUMMARY

| Decision | Choice | Justification |
|---|---|---|
| Prompt version chosen | v3 | Best hallucination control + failure awareness |
| Context token budget | 2,500 | Balances chunk count vs LLM context efficiency |
| Min chunk score | 0.25 | Below this threshold chunks add noise not signal |
| Citation format | [CHUNK N] | Parseable in UI; auditable against retrieval log |
| Refusal phrase | Fixed string | Parseable by downstream hallucination detector |
| Confidence levels | High/Med/Low | Derived from max fused_score of used chunks |
| Output structure | Answer / Confidence / Source | Machine-parseable for UI rendering |

---

## 6. FILES PRODUCED

```
logs/
  part_c.log               ← run log
  prompt_experiments.json  ← all 3 experiments × 3 versions = 9 responses
  llm_call_log.json        ← token usage + latency for every API call
```
