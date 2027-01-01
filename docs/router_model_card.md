# Model Card: `hoproute-router@champion` (v2)

## Model Overview
* **Registered Name / Alias:** `hoproute-router@champion` (Version `2`, MLflow Run `56fcd20b2a8e4061b49e03ebd6be526c`, source commit `4f3ab04`)
* **Model Type:** `lightgbm.LGBMClassifier` (`n_estimators=100`, `learning_rate=0.05`, `num_leaves=15`, `class_weight="balanced"`, `random_state=42`)
* **Serialization:** `cloudpickle` (`mlflow.sklearn` flavor) + local fallback `models/router/champion_router.pkl`
* **Task:** 3-class pre-retrieval query routing (`vector_hybrid`, `hybrid_fast`, `hybrid`) with `< 1 ms` CPU inference and zero LLM calls.
* **Prior Version:** Version `1` (MLflow Run `afa6a9a2e9fe4659a60acce480d8d18c`, `v2.0`) routed the middle tier to `graph_only`, which was replaced by `hybrid_fast` in Version `2` (`v2.1`) after failure analysis showed `graph_only` caused `5` of `8` sampled router misroutes.

## Intended Use
Used as the first-stage cascade router in `HopRoute` (`POST /query` and `scripts/run_eval.py --with-router`) to:
1. Dispatch single-hop / lexically direct queries to fast unreranked Qdrant hybrid search (`vector_hybrid`: Granite 384-d + SPLADE++ RRF, no Neo4j, no cross-encoder).
2. Dispatch medium multi-hop queries to unreranked Hybrid RRF (`hybrid_fast`: Qdrant + Neo4j RRF, `~259 ms` p95, no cross-encoder).
3. Reserve full `hybrid_rerank` (`hybrid`: Qdrant + Neo4j RRF + `jinaai/jina-reranker-v1-turbo-en`) for complex multi-hop bridge queries.

## Features (11 Zero-LLM Query Features)
Extracted deterministically in `src/hoproute/router/features.py`:
`char_length`, `token_count`, `avg_token_len`, `has_superlative`, `has_comparison`, `has_bridge_cue`, `has_temporal_cue`, `capitalized_spans_count`, `question_word_type`, `numeric_tokens_count`, `coordination_count`.

## Training & Evaluation Data
* **Training (`router_train.jsonl` / `router_train_labels_v21.jsonl`):** `600` questions (`200` each from `MuSiQue`, `2WikiMultihopQA`, `HotpotQA` official `train` splits).
* **Validation (`dev.jsonl` / `router_dev_labels_v21.jsonl`):** `150` questions (`50` each from official `validation` splits).
* **Held-Out Test (`test.jsonl`):** `450` frozen questions (`150` each, disjoint from `dev`).
* **Oracle Labeling Policy (`scripts/train_router.py`):** Assigns the cheapest retriever (`VECTOR_HYBRID` < `HYBRID_FAST` < `HYBRID`) achieving `Full-Support Recall@10 == 1.0`.

## Quantitative Performance

### Validation Metrics (`dev`, `n = 150`, Version 2)
* **Rule Baseline Macro-F1:** `0.2789`
* **Champion LightGBM Macro-F1:** **`0.5242`** | **Accuracy:** `0.5400` | **`val_graph_skip_rate`:** **`32.0%`**

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `vector` (`vector_hybrid`) | 0.77 | 0.47 | 0.58 | 79 |
| `hybrid_fast` | 0.37 | 0.56 | 0.44 | 25 |
| `hybrid` | 0.47 | 0.65 | 0.55 | 46 |

### End-to-End Held-Out Impact (`test.jsonl`, `n = 450`, `v2.1`)
* **Route Distribution:**
  * `vector_hybrid`: `151` (**`33.6%` `graph_skip_rate`**)
  * `hybrid_fast`: `121` (`26.9%`)
  * `hybrid`: `178` (`39.6%`)
  * **Total cross-encoder bypass (`rerank_skip_rate`):** **`60.4%`** (`272 / 450` queries)
* **Quality vs. Baselines (`v2.1`, unified `max_context=10` + strict missing-hop abstention):**
  * `Recall@10`: `0.7969` (vs. `0.8089` `hybrid_rerank`, `0.8009` `hybrid`)
  * `Full-Support@10`: `0.5978` (vs. `0.6200` `hybrid_rerank` = `-2.22` pts; up `+0.89` pts from `v1` router `0.5889`)
  * `MRR@10`: `0.9055` (vs. `0.9327` `hybrid_rerank`, `0.8712` `hybrid`)
  * `EM`: **`0.3333`** *(highest across all three `v2.1` strategies: `0.3267` `hybrid_rerank`, `0.3200` `hybrid`)*
  * `Token F1`: **`0.4540`** *(within `-0.33` F1 pts of `always-hybrid_rerank` `0.4573`, beating unreranked `hybrid` `0.4466`)*
  * `Citation Precision`: **`0.9578`** *(highest across all three `v2.1` strategies)*
  * `Faithfulness`: **`0.9667`** *(up `+23.56` pts from `v2.0` `0.7311`)*
  * `Router Misroutes` (`docs/failure_analysis.md`): dropped from `27` (`6.0%`) in `v1` to **`13` (`2.9%`)** in `v2` (**`-51.9%`**).
* **Latency Profile:** `p95 = 2,798.4 ms` (vs. `2,780.3 ms` `hybrid_rerank`, `259.4 ms` `hybrid`). Because `39.6%` of queries still route to `hybrid_rerank`, the 95th percentile remains inside the reranked cohort while `60.4%` of queries bypass cross-encoder latency.

### Version Progression Summary (`v1` $\rightarrow$ `v2` on `test.jsonl`, `n = 450`)

| Version | Middle Tier | `graph_skip_rate` | `rerank_skip_rate` | `Full-Support@10` | `Faithfulness` | Router Misroutes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`v1` (`v2.0`)** | `graph_only` | `32.4%` | `57.1%` | `0.5889` | `0.7311` | `27` (`6.0%`) |
| **`v2` (`v2.1`)** | `hybrid_fast` | **`33.6%`** | **`60.4%`** | **`0.5978`** | **`0.9667`** | **`13` (`2.9%`)** |

## Known Limitations & Future Improvements (`v2.2+`)
1. **Surface-only features:** Lexical/structural cues cannot observe whether two Wikipedia paragraphs share dense embedding proximity, capping 3-class validation macro-F1 at `~0.52–0.54`. Adding a lightweight cascade signal (e.g., top-1 minus top-5 Qdrant score margin) is a strong `v2.2` candidate.
2. **Tail (`p95`) latency under CPU reranking:** As long as `> 5%` of traffic uses CPU `jina-reranker-v1-turbo-en`, `p95` stays near `~2.8s`; GPU serving or confidence-thresholding `hybrid` routing would bring `p95` below `500 ms`.
3. **Domain shift sensitivity:** Trained on encyclopedic Wikipedia multi-hop QA; out-of-domain traffic (e.g., `AIR-Bench/qa_news_en` via `make drift-demo`) shifts routing proportions and is monitored in Arize Phoenix.
4. **MLflow Registry Schema Display:** Logged without `signature=infer_signature(...)` (cosmetic only—`MLflow` Registry UI displays `No schema`, with zero impact on `@champion` loading).