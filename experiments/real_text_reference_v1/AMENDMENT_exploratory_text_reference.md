# Exploratory amendment (7 Dec 2026, after the pre-registered KuaiRec run)

Pre-registered outcome (results/c2_validity.json): the validity gate failed for every encoder.

- V1 category coherence passed strongly for all encoders (precision 0.58–0.64 vs a 0.051 base rate).
- V2 history AUC failed for all encoders, and every AUC was *below* 0.5 (mml12 0.468, bgezh 0.476, MiniLM-ID 0.489, with tight CIs).

Per the plan, Parts A and B were therefore not run with the text reference. C4 ran: the ordering IQL > gate > BC holds under watch_ratio >= 2.

The amendment runs Parts A and B with `bgezh`, the encoder with the highest V1, as an **exploratory** analysis.

- **Why it is still informative.** The text reference is semantically valid by V1 but does not predict engagement by V2. Measuring conflict against it quantifies how engagement-driven policies relate to genuine item semantics. That is the thesis RQ3 question, even though the pre-registered gate was not met.
- **How it will be reported.** All results from this run are labelled exploratory and not pre-registered. The pre-registered decision stands: the semantic hypothesis H-T1 is reported as untestable under the plan.
