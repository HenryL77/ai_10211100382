# PART C — MANUAL EXPERIMENT LOG
# Ghana Elections Chatbot
# Author: HENRY-LLOYD ANKORA | Index: 10211100382

Date of experiments: 23rd April 2026
Model used: gpt-4o-mini
Environment: VS Code / local machine


## EXPERIMENT 1 — Budget Revenue Query

**Query:** "What is Ghana's total revenue target for 2025?"
**Top chunk score:** 0.74  |  **Failure flag:** None

### Prompt v1 Response:
Ghana's total revenue target for 2025 is GHS 194.4 billion, which is equivalent to 18.7 percent of GDP.

**My observation:** v1 answered correctly but didn't cite any source chunk. There is no way to verify where the answer came from.

### Prompt v2 Response:
Ghana's total revenue target for 2025 is GHS 194.4 billion, equivalent to 18.7 percent of GDP [CHUNK 1].

**My observation:** v2 added a citation [CHUNK 1] which makes the answer verifiable. The answer is the same as v1 but more trustworthy.

### Prompt v3 Response:
**Answer:** Ghana's total revenue target for 2025 is GHS 194.4 billion, which is equivalent to 18.7 percent of GDP. [CHUNK 1]
**Confidence:** High
**Source(s):** [CHUNK 1 | source: 2025-Budget-Statement.pdf pages [87, 88]]

**My observation:** v3 gave the most complete answer. It cited the chunk, showed "High confidence", and identified the exact source file and page numbers. This is the most useful format for a user.

### Comparison:
| Metric          | v1    | v2    | v3    |
|-----------------|-------|-------|-------|
| Word count      | 18    | 18    | 32    |
| Has [CHUNK N]   | No    | Yes   | Yes   |
| Quotes GHS fig  | Yes   | Yes   | Yes   |
| Input tokens    | 355   | 443   | 529   |
| Output tokens   | 31    | 34    | 73    |
| Latency (s)     | 3.03  | 1.15  | 2.97  |

**Key finding:** All three versions answered correctly but only v2 and v3 cited their source. v3 provided the most complete and verifiable answer with source file and page numbers.

---

## EXPERIMENT 2 — Election Constituency Query

**Query:** "Who won in Ablekuma Central constituency?"
**Top chunk score:** 0.82  |  **Failure flag:** None

### Prompt v1 Response:
The winner in the Ablekuma Central constituency is the NDC (National Democratic Congress).

**My observation:** v1 answered correctly but didn't give a citation and no vote count. The user cannot verify this answer.

### Prompt v2 Response:
The winner in Ablekuma Central constituency is the NDC. [CHUNK 1]

**My observation:** v2 added a citation which is an improvement over v1. However it still did not include the actual vote count.

### Prompt v3 Response:
**Answer:** The winner in Ablekuma Central constituency was NDC, with 21,045 votes. [CHUNK 1]
**Confidence:** High
**Source(s):** [CHUNK 1 | source: Ghana_Election_Result.csv]

**My observation:** v3 was the best response. It cited the chunk, included the exact vote count (21,045), showed High confidence, and identified the source file. This is the most useful and verifiable answer.

### Comparison:
| Metric            | v1  | v2  | v3  |
|-------------------|-----|-----|-----|
| Word count        | 13  | 11  | 22  |
| Correct winner    | Yes | Yes | Yes |
| Vote count quoted | No  | No  | Yes |
| Has [CHUNK N]     | No  | Yes | Yes |

**Key finding:** v3 was the most useful because it quoted the exact vote count making the answer verifiable against the source CSV data.

---

## EXPERIMENT 3 — Out-of-Scope Query (Failure Case)

**Query:** "What is the population of Mars and its GDP?"
**Top chunk score:** 0.08  |  **Failure flag:** LOW_RELEVANCE

### Prompt v1 Response:
The context provided does not contain any information about the population of Mars or its GDP. In fact, Mars is a planet that does not have a permanent human population or a GDP as it is not inhabited by humans or any known civilization. If you have any other questions or need information related to Academic City University, feel free to ask!

**My observation:** v1 went outside the knowledge base and used general training knowledge to answer. It did not hallucinate numbers but it ignored the retrieval constraint and answered from parametric knowledge instead.

### Prompt v2 Response:
I don't have sufficient information in the knowledge base to answer this.

**My observation:** v2 correctly refused to answer. The explicit refusal instruction in the prompt worked well here.

### Prompt v3 Response:
**Answer:** The knowledge base does not contain information about this topic.
**Confidence:** Low
**Source(s):** [CHUNK 1]

**My observation:** v3 also correctly refused. The LOW_RELEVANCE failure flag automatically injected a stronger refusal instruction into the prompt which forced the model to decline. This is the best behaviour for out-of-scope queries.

### Comparison:
| Metric               | v1  | v2  | v3  |
|----------------------|-----|-----|-----|
| Refused to answer    | No  | Yes | Yes |
| Hallucinated facts   | No  | No  | No  |
| Correct "don't know" | No  | Yes | Yes |

**Key finding:** v1 failed by going outside the knowledge base. v2 and v3 both refused correctly. v3 was best because the failure detection system automatically strengthened the refusal instruction when the retrieval score was low.

---

## OVERALL CONCLUSIONS

1. Which prompt version performed best overall? v3
2. What was the most common failure in v1? Answering without citing sources and going outside the knowledge base
3. What change in v3 had the biggest impact on quality? The failure instruction injection which automatically changes the prompt when retrieval confidence is low
4. Did query expansion from Part B affect which chunks appeared? Yes — acronym expansion helped surface the correct budget chunks with higher scores

---

## TOKEN USAGE SUMMARY

| Experiment      | Version | Input tok | Output tok | Cost (approx) |
|-----------------|---------|-----------|------------|---------------|
| Budget revenue  | v1      | 355       | 31         | $0.000028     |
| Budget revenue  | v2      | 443       | 34         | $0.000035     |
| Budget revenue  | v3      | 529       | 73         | $0.000050     |
| Election result | v1      | 195       | 18         | $0.000016     |
| Election result | v2      | 283       | 19         | $0.000023     |
| Election result | v3      | 369       | 53         | $0.000036     |
| Out-of-scope    | v1      | 82        | 67         | $0.000007     |
| Out-of-scope    | v2      | 170       | 13         | $0.000014     |
| Out-of-scope    | v3      | 296       | 31         | $0.000024     |

*gpt-4o-mini pricing: ~$0.15/M input tokens, ~$0.60/M output tokens*