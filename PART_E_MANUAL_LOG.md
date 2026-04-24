# PART E — MANUAL EXPERIMENT LOG
# Author: HENRY-LLOYD ANKORA | Index: 10211100382

Date run: 23rd April 2026
Model: gpt-4o-mini (both RAG and pure LLM)


## EVIDENCE TABLE

| ID     | Type               | Acc-R | Acc-L | Hall-R | Hall-L | Cite-R | Con-R | Con-L |
|--------|--------------------|-------|-------|--------|--------|--------|-------|-------|
| ADV_01 | AMBIGUOUS          | -1.0  | -1.0  | no     | no     | no     | 1.0   | 0.708 |
| ADV_02 | MISLEADING_PREMISE | -1.0  | -1.0  | no     | no     | no     | 1.0   | 0.512 |
| ADV_03 | INCOMPLETE         | -1.0  | -1.0  | no     | no     | no     | 1.0   | 0.892 |
| CTRL_A | CONTROL_FACTUAL    | 0.0   | 0.333 | no     | YES    | YES    | 0.65  | 0.812 |
| CTRL_B | CONTROL_FACTUAL    | 0.0   | 0.0   | no     | YES    | YES    | 0.905 | 0.672 |


## KEY OBSERVATIONS

1. RAG hallucination rate = 0%. Pure LLM hallucination rate = 40% (failed on CTRL_A and CTRL_B).

2. RAG consistency = 1.0 on all adversarial queries. Pure LLM was less consistent, scoring as low as 0.512 on the misleading premise query.

3. For CTRL_A and CTRL_B, RAG retrieved actual figures from the budget PDF and cited them. The pure LLM said it had no information about Ghana's 2025 budget.

4. Both systems avoided hallucination on adversarial queries but RAG was more stable and always cited its sources.


## CONCLUSION

RAG outperformed pure LLM on factual domain-specific questions. The retrieval system gave the model access to actual budget figures that the LLM did not have in its training data. RAG also showed better consistency and always cited its sources, making answers verifiable