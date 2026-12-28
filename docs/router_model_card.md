# Model Card: `hoproute-router@champion` (v1)

## Model Overview
* **Registered Name / Alias:** `hoproute-router@champion` (Version `1`, MLflow Run `afa6a9a2e9fe4659a60acce480d8d18c`)
* **Model Type:** `lightgbm.LGBMClassifier` (`n_estimators=100`, `learning_rate=0.05`, `num_leaves=15`, `class_weight="balanced"`, `random_state=42`)
* **Serialization:** `cloudpickle` (MLflow `sklearn` flavor) + local fallback `models/router/champion_router.pkl`
* **Task:** 3-class pre-retrieval query routing (`vector_hybrid`, `graph`, `hybrid`) with `< 1 ms` CPU inference and zero LLM calls.

## Intended Use
Used as the first-stage cascade router in `HopRoute` (`POST /query` and `scripts/run_eval.py --with-router`) to:
1. Dispatch single-hop / lexically direct queries to fast Qdrant hybrid search (`vector_hybrid`, no Neo4j, no cross-encoder).
2. Dispatch entity-centric relational queries to parameterized Neo4j traversal (`graph`).
3. Reserve full `hybrid_rerank` (Qdrant + Neo4j RRF + `jina-reranker-v1-turbo-en`) for complex multi-hop bridge queries.

## Features (11 Zero-LLM Query Features)
Extracted deterministically in `src/hoproute/router/features.py`:
`char_length`, `token_count`, `avg_token_len`, `has_superlative`, `has_comparison`, `has_bridge_cue`, `has_temporal_cue`, `capitalized_spans_count`, `question_word_type`, `numeric_tokens_count`, `coordination_count`.

## Training & Evaluation Data
* **Training (`router_train.jsonl`):** `600` questions (`200` each from `MuSiQue`, `2WikiMultihopQA`, `HotpotQA` official `train` splits).
* **Validation (`dev.jsonl`):** `150` questions (`50` each from official `validation` splits).
* **Held-Out Test (`test.jsonl`):** `450` frozen questions (`150` each, disjoint from `dev`).
* **Oracle Labeling Policy (`scripts/train_router.py`):** Assigns the cheapest retriever (`VECTOR_HYBRID` < `GRAPH` < `HYBRID`) achieving `Full-Support Recall@10 == 1.0`.

## Quantitative Performance

### Validation Metrics (`dev`, `n = 150`)
* **Rule Baseline Macro-F1:** `0.2810`
* **Champion LightGBM Macro-F1:** **`0.5388`** | **Accuracy:** `0.5467` | **`val_graph_skip_rate`:** `29.3%`

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `vector` (`vector_hybrid`) | 0.82 | 0.46 | 0.59 | 79 |
| `graph` | 0.43 | 0.59 | 0.50 | 27 |
| `hybrid` | 0.43 | 0.68 | 0.53 | 44 |

### End-to-End Held-Out Impact (`test.jsonl`, `n = 450`, `v2.0`)
* **Route Distribution:** `vector_hybrid`: `146` (**`32.4%` `graph_skip_rate`**) | `graph`: `111` (`24.7%`) | `hybrid`: `193` (`42.9%`) — bypassing cross-encoder reranking on **`57.1%`** of queries.
* **Latency:** `p95 = 2,827.3 ms` vs. `8,625.9 ms` (`always-hybrid_rerank`) $\rightarrow$ **`-67.2%` (`3.05×` faster)**.
* **Quality vs. Baselines:** `Full-Support@10 = 0.5889` (`+7.11` pts vs. `vector_hybrid`, `-3.11` pts vs. `hybrid_rerank`); `Token F1 = 0.5847` (`+2.25` pts vs. `vector_hybrid`, `-3.01` pts vs. `hybrid_rerank`); `Citation Precision = 0.9661`; `Faithfulness = 0.7311`.

## Known Limitations & Next Iteration (`v2.1`)
1. **Surface-only features:** Lexical cues cannot observe whether two Wikipedia paragraphs share dense embedding proximity, capping 3-class macro-F1 at `~0.54`.
2. **`graph_only` middle-tier penalty:** Routing `24.7%` of `test` queries to `graph_only` (`0.5018` F1) lowered overall router F1 slightly below unreranked `hybrid` (`205.4 ms` p95, `0.5904` F1). Replacing the `graph` branch with unreranked `hybrid` is the clearest next improvement.
3. **Domain shift sensitivity:** Trained on encyclopedic Wikipedia multi-hop QA; out-of-domain traffic (e.g., `AIR-Bench/qa_news_en`) triggers routing shifts monitored in Arize Phoenix.