# Experiment plan: caption-only reference validity (KuaiRec)

Committed before any caption-only measure is computed. Answers v4 review issue M2: V1 is circular, because the encoded text includes category names and topic tags.

## Design
- **Text** (`caption_only.caption_only_text`). Caption and manual cover text only. No topic tags and no category-name fields. Category names that appear verbatim in an item's caption text are removed.
- **Encoders.** mml12 (`paraphrase-multilingual-MiniLM-L12-v2`) and bgezh (`BAAI/bge-small-zh-v1.5`), the same encoders as the main study.
- **Coverage.** Report the share of items with non-empty caption-only text. V1 uses only those items. V2 uses all items; items with empty text get the encoding of the empty string, which is reported.

## Measures
- **V1.** `real_text.category_coherence` on first-level categories (k = 10, 3,000 queries, 2,000 bootstrap draws), restricted to items with non-empty caption-only text.
- **V2 and V2-pop.** `pop_matched.auc_suite`, every-view test positives.
- **Small-matrix AUC.** `placebo.small_matrix_auc`, liked (watch ratio ≥ 2) vs rejected (< 0.5), exposure-free.

## Decision rules
- If caption-only V1 is below 3× chance for both encoders, remove the claim that caption embeddings "recover categories" and describe V1 as measuring the category names in the text.
- If it is at least 3× chance for both, the claim stands with the caption-only numbers. Otherwise, report per encoder.
- V2, V2-pop and the small-matrix AUC follow the Part 2 rule of EXPERIMENT_PLAN_placebo.md.

## Outputs
`results/kuairec/caption_only.json`.
