# ============================================================
# PART E — EVALUATION DESIGN DECISIONS
# Ghana Elections Chatbot
# Author: HENRY-LLOYD ANKORA | Index: 10211100382
# ============================================================

## 1. ADVERSARIAL QUERY DESIGN

### Why these specific adversarial types?

The three adversarial categories probe different failure modes:

| ID     | Type                 | Failure it exposes                          |
|--------|----------------------|---------------------------------------------|
| ADV_01 | Ambiguous entity     | Retrieval returns wrong-referent chunks     |
| ADV_02 | False premise        | LLM reinforces user's incorrect assumption  |
| ADV_03 | Incomplete input     | System cannot form a coherent retrieval query|

These are grounded in the NLP literature on RAG failure modes
(Lewis et al., 2020; Shuster et al., 2021 — "faithfulness" and
"hallucination" in retrieval-augmented generation).

---

## 2. METRICS DESIGN

### Accuracy Score (keyword match)
- **Why:** Deterministic, verifiable, reproducible
- **Limitation:** Cannot catch semantic paraphrases of correct answers
- **Formula:** `matched_keywords / total_required_keywords`

### Hallucination Flag (heuristic)
- **Why:** Automated proxy for manual hallucination detection
- **How:** Detects responses with specific numbers not in ground truth,
  combined with long confident responses (>40 words) and no citation
- **Limitation:** False positives possible when LLM correctly knows
  a different fact from a different time period

### Citation Presence
- **Why:** Direct measure of RAG grounding — a cited response is
  verifiable; an uncited one is not
- **How:** Regex for `[CHUNK N]` pattern in response

### Consistency Score (Jaccard similarity)
- **Why:** Measures run-to-run stability. A hallucinating system
  often produces inconsistent answers because it is generating
  without grounding
- **How:** `|tokens_run1 ∩ tokens_run2| / |tokens_run1 ∪ tokens_run2|`
- **Interpretation:** > 0.6 = consistent; < 0.4 = unstable

### Specificity Score
- **Why:** Grounded responses contain more named entities and numbers
  (GHS 194.4 billion, NDC, Ablekuma Central) vs vague answers
- **How:** `(number_count + proper_noun_count × 0.5) / word_count`

---

## 3. COMPARISON METHODOLOGY

### Why same model for both RAG and pure LLM?
Using `claude-haiku-4-5-20251001` for both conditions isolates the
effect of retrieval from model capability differences. If the same
model produces better answers with RAG context than without, the
improvement is attributable solely to the retrieval pipeline.

### Why run each query twice?
To compute consistency scores. A single run cannot distinguish
a good answer from a lucky hallucination. Two runs showing the
same specific figure (e.g. GHS 194.4 billion) strongly suggests
the model actually retrieved and processed that fact rather than
guessing.

### Why include control queries (CTRL_A, CTRL_B)?
Adversarial queries test failure modes, but do not show where RAG
adds the most value. Control queries with verifiable ground truth
provide the positive evidence: RAG is measurably more accurate on
specific factual questions about the dataset.

---

## 4. EXPECTED OUTCOMES

Based on the system design, the following outcomes are predicted:

| Query  | RAG better? | Why |
|--------|-------------|-----|
| ADV_01 | Depends on failure detection | If LOW_RELEVANCE triggers correctly, RAG = better (refuses). If not, both may hallucinate |
| ADV_02 | Yes | CSV chunks contain actual election results to contradict false premise |
| ADV_03 | Marginal | RAG may surface tax chunks; LLM may hallucinate a completed question |
| CTRL_A | Yes | Budget PDF contains exact GHS 194.4 billion figure |
| CTRL_B | Yes | Budget PDF contains verbatim theme text |

---

## 5. OUTPUT FILES

```
logs/
  part_e.log               ← full run log
  part_e_evaluation.json   ← all responses + metrics in JSON
PART_E_MANUAL_LOG.md       ← fill in manually after running
```
