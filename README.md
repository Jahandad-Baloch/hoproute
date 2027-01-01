# HopRoute: Verified Adaptive GraphRAG & Retrieval Ops Platform

[![CI](https://github.com/Jahandad-Baloch/hoproute/actions/workflows/ci.yml/badge.svg)](https://github.com/Jahandad-Baloch/hoproute/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

📄 **Technical Case Study:** [When Does GraphRAG Actually Pay Off? (Hashnode)](https://jbaloch.hashnode.dev/when-does-graphrag-pay-off-hoproute)

**HopRoute** is a production-oriented hybrid retrieval and LLMOps platform built to answer two empirical engineering questions:

1. **H1 (Retrieval Efficacy):** On multi-hop questions (2–4 hops), does combining **Qdrant** hybrid search (dense + neural sparse SPLADE + RRF) with **Neo4j** knowledge-graph traversal and cross-encoder reranking significantly outperform vector-only retrieval?
2. **H2 (Adaptive Efficiency):** Can a lightweight, zero-LLM **LightGBM query router** registered in **MLflow (`@champion`)** bypass graph traversal and cross-encoder overhead on simpler queries while preserving multi-hop answer quality—and be traced end-to-end in **Arize Phoenix**?

---

## Headline Results (Frozen `test.jsonl`, `n = 450` Multi-Hop Questions)

Evaluated over a shared, deduplicated **12,970-chunk** Wikipedia corpus (`MuSiQue` + `2WikiMultihopQA` + `HotpotQA`) using `ibm-granite/granite-embedding-small-english-r2`, `prithivida/Splade_PP_en_v1`, `jinaai/jina-reranker-v1-turbo-en` (`cand=15`), `nvidia/nemotron-3.5-lightning` (`reasoning.effort="none"`), and OpenRouter's calibrated single-pass decision judge `nvidia/nemotron-3.5-decision-8b`:

### `v2.1` Closed-Loop Benchmark (Strict Abstention + `HYBRID_FAST` Router v2 + `top_k=10` Context)

| Strategy | Recall@10 | Full-Support@10 | MRR@10 | p95 Latency | EM | Token F1 | Citation Prec. | Faithfulness | Cost (`450` Qs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`hybrid`** *(Qdrant + Neo4j RRF, no rerank)* | 0.8009 | **0.6200** | 0.8712 | **259.4 ms** | 0.3200 | 0.4466 | 0.9467 | **0.9689** | $0.1686 |
| **`hybrid_rerank`** *(Always-Hybrid + jina)* | **0.8089** | **0.6200** | **0.9327** | 2,780.3 ms | 0.3267 | **0.4573** | 0.9511 | 0.9644 | $0.1655 |
| **`learned_router`** *(v2.1 LightGBM `@champion` v2)* | 0.7969 | 0.5978 | 0.9055 | 2,798.4 ms | **0.3333** | 0.4540 | **0.9578** | 0.9667 | **$0.0562*** |

> *`*` Cost note: `learned_router` ran after `hybrid` and `hybrid_rerank` in `hoproute-ablations-v2.1`, so overlapping queries hit the L1 SQLite `PromptCache` (`$0.00` incremental cost).*

### `v2.0` Baseline Benchmark (`n = 450`, Permissive Synthesis + `graph_only` Router v1)

| Strategy | Recall@10 | Full-Support@10 | MRR@10 | p95 Latency | EM | Token F1 | Citation Prec. | Faithfulness | Cost (`450` Qs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`vector_hybrid`** *(Qdrant + jina rerank)* | 0.7554 | 0.5178 | 0.9294 | 2,481.0 ms | 0.4511 | 0.5622 | 0.9511 | 0.7067 | $0.0949 |
| **`graph_only`** *(Neo4j 1–2 hop Cypher)* | 0.6546 | 0.4822 | 0.7000 | **97.3 ms** | 0.3978 | 0.5018 | 0.9439 | 0.6822 | $0.0783 |
| **`hybrid`** *(Qdrant + Neo4j RRF, no rerank)* | 0.7939 | 0.6044 | 0.8693 | **205.4 ms** | 0.4756 | 0.5904 | **0.9689** | **0.7556** | $0.1048 |
| **`hybrid_rerank`** *(Always-Hybrid + jina)* | **0.8093** | **0.6200** | **0.9337** | 8,625.9 ms | **0.4911** | **0.6148** | 0.9667 | 0.7444 | $0.0520 |
| **`learned_router`** *(v2.0 LightGBM `@champion` v1)* | 0.7820 | 0.5889 | 0.8786 | 2,827.3 ms | 0.4667 | 0.5847 | 0.9661 | 0.7311 | $0.0979 |

### Key Empirical Findings
* **H1 Validated (Retrieval & End-to-End Answer Quality):** On `dev` (`n=150`), `hybrid_rerank` beat `vector_hybrid` by **`+10.67` pts `Full-Support@10`** (**95% paired bootstrap CI `[+0.0467, +0.1667]`, `p = 0.001`**). On frozen `test` (`n=450`, `v2.0`), `hybrid_rerank` beat `vector_hybrid` by **`+10.22` pts `Full-Support@10`** (`0.6200` vs. `0.5178`), **`+5.26` pts `Token F1`** (`0.6148` vs. `0.5622`), **`+4.00` pts `EM`** (`0.4911` vs. `0.4511`), and **`+3.77` pts `Faithfulness`** (`0.7444` vs. `0.7067`).
* **H2 Validated (`v2.0` $\rightarrow$ `v2.1` Error-Driven Iteration):** Replacing the weak `graph_only` middle router tier with unreranked `hybrid_fast` (`205–259 ms` p95), aligning context to `top_k=10`, and adding missing-hop abstention rules lifted `learned_router` (`@champion` v2) to **`0.7969` Recall@10** and **`0.4540` Token F1**—within **`-0.33` F1 points** of `always-hybrid_rerank` (`0.4573`, clearing the `<= 2.0` F1 goal) with highest `EM` (`0.3333`) and `Citation Precision` (`0.9578`). The v2 router skipped graph traversal on **`33.6%`** (`151/450`) and bypassed cross-encoder reranking on **`60.4%`** (`272/450`) of queries, cutting router misroutes by **51.9%** (`27` $\rightarrow$ `13`) and hallucinations by **71.9%** (`32` $\rightarrow$ `9`) while raising faithfulness from `0.7311` to **`0.9667`**.
* **Calibrated Decision Judge:** On `100` human-annotated `dev` outputs (`68 / 32` split, `1` abstention), `nvidia/nemotron-3.5-decision-8b` improved from `75.0%` agreement (`κ = 0.5240`) at threshold `0.50` to **`82.0%` agreement (`κ = 0.6469`)** at threshold `0.90`.

---

## System Architecture

```mermaid
flowchart TB
    subgraph INGEST["01 · Offline Ingestion, Verification and Dual Storage"]
        direction TB
        DS["<b>Benchmark Datasets</b><br/>MuSiQue · 2Wiki · HotpotQA<br/>600 train · 150 dev · 450 test<br/>12,970 deduplicated chunks"]

        VINDEX["<b>FastEmbed ONNX</b><br/>Granite-Small-R2 (384d)<br/>+ SPLADE++ Neural Sparse"]
        QD[("<b>Qdrant v1.20.3</b><br/>hoproute_chunks_prod")]

        EXT["<b>OpenRouter Extractor</b><br/>ling-3.0-flash<br/>pack=5 · effort=none"]
        GATE["<b>Grounding Gate</b><br/>81,422 verified (98.9%)<br/>890 rejected"]
        ER["<b>Entity Resolution</b><br/>Aliases + Cosine ≥ 0.90"]
        NJ[("<b>Neo4j 2026.10.2</b><br/>48,850 Entities · 77,395 Edges<br/>100% source_chunk_id")]

        DS --> VINDEX --> QD
        DS --> EXT --> GATE --> ER --> NJ
    end

    subgraph LIFECYCLE["02 · Router Training and MLflow Registry"]
        direction LR
        RT["<b>Oracle Labeling</b><br/>600 train + 150 dev<br/>vector → hybrid_fast → hybrid"]
        TRAIN["<b>Router Training</b><br/>Rule vs LogReg vs LightGBM<br/>11 zero-LLM features"]
        MLF[("<b>MLflow 3.18.1 Registry</b><br/>hoproute-router@champion v2<br/>Val F1: 0.524 · Skip: 32%")]

        RT --> TRAIN --> MLF
    end

    subgraph SERVING["03 · Online Adaptive Serving and Verification (FastAPI)"]
        direction TB
        CLIENT(["<b>Client / curl / drift_ood.jsonl</b>"])
        API["<b>FastAPI Endpoint</b><br/>POST /query · GET /health"]
        ROUTER["<b>LearnedRouter (@champion v2)</b><br/>sub-1ms · 33.6% graph skip<br/>60.4% rerank skip"]

        VEC["<b>Vector Hybrid</b><br/>Qdrant Dense + SPLADE<br/>~50 ms"]
        HYB_FAST["<b>Hybrid Fast</b><br/>Qdrant + Neo4j RRF<br/>259 ms p95"]
        HYB_RERANK["<b>Hybrid + Rerank</b><br/>RRF + jina-reranker-v1-turbo<br/>2.8 s p95 · cand=15"]

        GEN["<b>GroundedGenerator</b><br/>OpenAI SDK → OpenRouter<br/>nemotron-3.5-lightning<br/>L1 SQLite + L2 Edge Cache"]
        CIT["<b>CitationVerifier</b><br/>Inline [chunk_id] check<br/>and Missing-Hop Abstention"]

        CLIENT --> API --> ROUTER
        ROUTER -->|"33.6%"| VEC
        ROUTER -->|"26.9%"| HYB_FAST
        ROUTER -->|"39.6%"| HYB_RERANK
        VEC --> GEN
        HYB_FAST --> GEN
        HYB_RERANK --> GEN
        GEN --> CIT
    end

    subgraph EVALCI["04 · Evaluation, Calibration and CI Gate"]
        direction TB
        EVAL["<b>Benchmark Harness</b><br/>run_eval.py (test n=450)<br/>Recall · F1 · Bootstrap CI"]
        JUDGE["<b>Decision Judge</b><br/>/api/v1/decisions<br/>nemotron-3.5-decision-8b<br/>κ = 0.6469 @ 0.90"]
        CI["<b>GitHub Actions CI</b><br/>ruff · mypy --strict<br/>pytest (81%) · regression"]

        EVAL --> JUDGE
        CI -.->|"gates"| EVAL
    end

    subgraph OBS["05 · Runtime Observability and Drift"]
        direction TB
        OTEL["<b>OpenInference OTLP</b><br/>HTTP :6006 · Spans:<br/>CHAIN → GUARDRAIL →<br/>RETRIEVER → LLM"]
        PHX[("<b>Arize Phoenix v22.1.0</b><br/>Project: hoproute<br/>Waterfalls and OOD Drift")]

        OTEL --> PHX
    end

    %% Strict downward cross-layer links (enforces 01 -> 02 -> 03 -> 04/05 order)
    QD -.->|"label + search"| RT
    NJ -.->|"label + search"| RT
    MLF -.->|"load @champion + run_id"| ROUTER
    QD -.->|"dense + SPLADE"| VEC
    QD -.->|"RRF"| HYB_FAST
    NJ -.->|"1-2 hop Cypher"| HYB_FAST
    QD -.->|"RRF"| HYB_RERANK
    NJ -.->|"1-2 hop Cypher"| HYB_RERANK
    CIT -.->|"offline test eval"| EVAL
    CIT -.->|"spans + mlflow.run_id"| OTEL

    %% Node styling
    classDef external fill:#334155,stroke:#94a3b8,stroke-width:1.5px,color:#f8fafc
    classDef ingest fill:#1e3a8a,stroke:#60a5fa,stroke-width:1.5px,color:#eff6ff
    classDef lifecycle fill:#78350f,stroke:#fbbf24,stroke-width:1.5px,color:#fef3c7
    classDef serving fill:#065f46,stroke:#34d399,stroke-width:1.5px,color:#ecfdf5
    classDef evalci fill:#1e293b,stroke:#94a3b8,stroke-width:1.5px,color:#f8fafc
    classDef obs fill:#581c87,stroke:#c084fc,stroke-width:1.5px,color:#faf5ff

    class CLIENT external
    class DS,VINDEX,QD,EXT,GATE,ER,NJ ingest
    class RT,TRAIN,MLF lifecycle
    class API,ROUTER,VEC,HYB_FAST,HYB_RERANK,GEN,CIT serving
    class EVAL,JUDGE,CI evalci
    class OTEL,PHX obs

    %% Subgraph styling
    style INGEST fill:#0f172a,stroke:#3b82f6,stroke-width:2px,color:#93c5fd
    style LIFECYCLE fill:#451a03,stroke:#eab308,stroke-width:2px,color:#fde68a
    style SERVING fill:#052e25,stroke:#10b981,stroke-width:2px,color:#6ee7b7
    style EVALCI fill:#111827,stroke:#64748b,stroke-width:2px,color:#cbd5e1
    style OBS fill:#2e1065,stroke:#a855f7,stroke-width:2px,color:#d8b4fe
```

### Complementary Tool Boundaries: MLflow vs. Arize Phoenix
* **MLflow (`>=3.18.1`):** Manages the **offline experiment & model lifecycle**—tracking embedding/sparse/reranker sweeps, paired bootstrap artifacts, and versioning `hoproute-router@champion` in the Model Registry.
* **Arize Phoenix (`22.1.0`, Elastic-2.0 source-available):** Manages **runtime observability & diagnostics**—capturing `CHAIN -> RETRIEVER -> LLM` span waterfalls, token/cost telemetry, and out-of-distribution query drift (`AIR-Bench/qa_news_en`), correlated back to MLflow via `mlflow.run_id`.

---

## Tech Stack & Empirical Design Decisions

| Component | Locked Choice | Why Chosen (Evidence in Repo) |
| :--- | :--- | :--- |
| **Vector DB & ONNX Runtime** | `qdrant/qdrant:v1.20.3` + `fastembed v0.9.1` | Supports named dense + sparse vectors, server-side BM25 IDF, native RRF `Prefetch`, and `chunk_id` payload filters (`ADR-002`). |
| **Dense + Sparse Encoders** | `ibm-granite/granite-embedding-small-english-r2` (384d) + `prithivida/Splade_PP_en_v1` | Granite (`30–58 ms` p95) outperformed `Qwen3-Embedding-0.6B-Q` (`0.7617` vs `0.7228` Recall@10, `24×` faster on CPU); SPLADE beat `Qdrant/bm25` by `+7.56` pts Recall@10. |
| **Cross-Encoder Reranker** | `jinaai/jina-reranker-v1-turbo-en` | 8K-context ONNX reranker running in `2.40s` p95 (`cand=15`), `10–28×` faster than `bge-reranker-v2-m3-int8` (`24–67s`) while outperforming `ms-marco-MiniLM-L-6-v2` (`512`-token cap). |
| **Knowledge Graph** | `neo4j:2026.10.2` (Cypher 25 `SEARCH`) | Uses `CYPHER 25 SEARCH ... IN FULLTEXT INDEX` + cosine entity rescoring + degree-capped 1–2 hop Cypher templates rather than brittle text-to-Cypher (`ADR-001`, `ADR-004`). |
| **LLM SDK & Caching** | `openai` SDK $\rightarrow$ OpenRouter + SQLite `PromptCache` | Avoids `OPENAI_API_KEY` silent fallback, supports `reasoning.effort="none"`, L2 `X-OpenRouter-Cache`, and L1 SQLite caching. `inclusionai/ling-3.0-flash` extracted `12,401` packed chunks with `0` errors for `$0.30`. |
| **Judge Evaluator** | `nvidia/nemotron-3.5-decision-8b` (`/api/v1/decisions`) | Single-pass probabilistic grading (`faithful` + `relevant`) with `$0` output tokens and zero JSON parsing failures. |
| **Router ML** | `lightgbm v4.7.0` (`@champion` v2) | Trained on 600 `router_train` queries (`1.8s`, `val_macro_f1 = 0.5242`, `val_graph_skip_rate = 32.0%`); serialized via `cloudpickle` for MLflow 3.18 compatibility. |

---

## Ablation & Pipeline Highlights

### 1. Vector & Reranker Ablations (`dev`, `n=150`)
* **Dense vs. Sparse vs. RRF:** `granite-small-r2` (`0.7617` Recall@10) + `Qdrant/bm25` (`0.6594`) showed weak BM25 dragging unweighted RRF down (`0.7522`), whereas pairing `Qwen3-Embedding-0.6B-Q` (`0.7228` with official query instruction) + `Splade_PP_en_v1` (`0.7350`) lifted RRF (`0.7528`) above both individual retrievers.
* **Colab T4 Precomputation:** Heavy corpus embeddings (`corpus_prod.parquet`, `36.8 MB`) were computed on Colab T4 (`44s` Granite + `3m18s` SPLADE) and loaded locally into Docker Qdrant via `scripts/upsert_precomputed.py`.

### 2. Knowledge Graph Audit (`12,970` Chunks)
* **Deterministic Grounding Gate (`verify_extractions`):** `81,422` triples verified, `890` ungrounded/self-loop triples rejected (`98.9%` pass rate) and saved to `data/processed/rejected_triples.jsonl`.
* **Structural Recall Check (`2WikiMultihopQA`):** **`0.776`** (`97 / 125` gold evidence triples recovered).
* **Neo4j Graph Footprint:** `12,970` `Chunk` nodes, `48,850` resolved `Entity` nodes, `77,395` `RELATED_TO` edges, **`100.0%` `source_chunk_id` provenance coverage**.

### 3. Honest Limitations & Engineering Lessons
* **Multi-hop 3–4 Hop Ceiling:** On `dev`, `hybrid_rerank` reached **`0.9800` Full-Support@10 on HotpotQA** and **`0.7000` on 2Wiki**, but **`0.3800` on MuSiQue** (`0.1739` on `3plus_hop` queries) because 2-hop Cypher caps cannot bridge 4-hop chains unless an intermediate bridge entity is directly linked from the query.
* **EM vs. Citation Conciseness:** Low `EM` (`~0.03`) vs. `Faithfulness` (`~0.96`) reflects verbose phrasing against strict single-span SQuAD/HotpotQA ground truth (`strip_citations` removes `[chunk_id]` tags before scoring).
* **Judge Threshold Calibration & Unicode Citation Formatting:** Threshold calibration against `100` human-annotated `dev` answers showed `nvidia/nemotron-3.5-decision-8b` is slightly over-optimistic in the `[0.50, 0.89]` zone—requiring a `0.90` cutoff to achieve `82.0%` agreement (`κ = 0.6469`). Additionally, `v2.1` failure auditing revealed that `Citation Violation` cases (`5.3%`) were predominantly valid 16-hex chunk IDs emitted inside full-width Unicode brackets `【...】` rather than ASCII `[...]`, pointing to a trivial normalization improvement for `v2.2`.

---

## Quick Start

### Prerequisites
* Python `3.12` + [`uv`](https://docs.astral.sh/uv/)
* Docker & Docker Compose `v2.20+`
* OpenRouter API key (`OPENROUTER_API_KEY` in `.env`) for LLM synthesis/judging (not needed for `make check` or `retrieval` mode)

### 1. Install, Boot Stack & Run Offline Checks
```bash
cp .env.example .env   # Add OPENROUTER_API_KEY if running LLM extraction/synthesis
make install           # Sync locked environment via uv
make up                # Start Neo4j, Qdrant, MLflow (:5000), Arize Phoenix (:6006)
make smoke             # Generate offline 6-chunk / 4-question fixture in data/sample/
make check             # Run ruff, mypy --strict (52 files), and offline unit/regression tests
```

### 2. Reproduce Frozen Splits, Ingestion & Benchmarks
```bash
make data-drift        # Freeze 600/150/450 splits + 12,970 corpus + 100 AIR-Bench OOD queries
make data-verify       # Verify SHA-256 checksums against data/processed/manifest.json

# Run Qdrant vector ablations into MLflow
uv run python scripts/run_vector_ablation.py --split dev --recreate-index --upsert-only --batch-size 8
uv run python scripts/run_vector_ablation.py --split dev --skip-upsert

# Verify triples & load Neo4j KG (using existing raw_triples.jsonl or --extract)
uv run python scripts/ingest.py --triples-file data/processed/raw_triples.jsonl --load-neo4j --clear-neo4j

# Train & promote LightGBM router (@champion) in MLflow
uv run python scripts/train_router.py
```

### 3. Serve API & Simulate OOD Drift in Arize Phoenix
```bash
# Terminal 1: Start FastAPI serving layer (loads MLflow @champion router)
uv run uvicorn hoproute.api.app:app --host 0.0.0.0 --port 8000

# Terminal 2: Query live endpoint & replay 25 OOD news queries
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Where was the place of death of Sibylla Of Burgundy, Duchess Of Burgundy'\''s father?"}' | jq

uv run python scripts/simulate_drift.py --count 25
```
* **MLflow UI:** `http://localhost:5000` (`hoproute-ablations`, `hoproute-ablations-v1`, `hoproute-ablations-v2`, `hoproute-ablations-router`, Models $\rightarrow$ `hoproute-router@champion`)
* **Arize Phoenix UI:** `http://localhost:6006` (Project `hoproute`: `CHAIN -> RETRIEVER -> LLM` traces & UMAP drift)
* **Neo4j Browser:** `http://localhost:7474`

---

## Repository Structure

```text
hoproute/
├── .github/workflows/ci.yml        # Ruff, mypy --strict, unit tests, cached regression gate
├── docker-compose.yml              # Neo4j 2026.10.2, Qdrant v1.20.3, MLflow 3.18.1+, Phoenix v22.1.0
├── Makefile                        # install, up, down, smoke, data, data-verify, lint, test, check
├── pyproject.toml                  # Locked dependencies (uv.lock), strict mypy & ruff rules
├── data/
│   ├── sample/                     # 6-chunk / 4-question offline CI smoke fixture
│   └── processed/                  # Frozen splits, SHA-256 manifest, triples, router labels
├── docs/
│   ├── adr/                        # 4 Architecture Decision Records (Neo4j, Qdrant, MLflow/Phoenix, Cypher)
│   ├── images/                     # MLflow, Neo4j, and Phoenix visual proofs
│   ├── failure_analysis.md         # Structured error taxonomy from Phoenix traces
│   └── router_model_card.md        # Router features, training splits, calibration & limitations
├── notebooks/                      # Colab T4 batch embedding & extraction notebooks
├── scripts/                        # CLI runners: prepare_datasets, ingest, probe_models, train_router, run_eval, simulate_drift
├── src/hoproute/
│   ├── contracts/                  # HopRouteSettings (.env) & Pydantic v2 schemas
│   ├── vector/                     # FastEmbed ONNX encoders & Qdrant hybrid RRF store
│   ├── ingestion/                  # Packed LLM extractor, grounding gate, two-stage entity resolver
│   ├── graph/                      # Neo4j Bolt store & provenance audits
│   ├── retrieval/                  # BaseRetriever, VectorRetriever, GraphRetriever, HybridRetriever
│   ├── generation/                 # OpenAI-SDK OpenRouter client, SQLite cache, CitationVerifier, GroundedGenerator
│   ├── eval/                       # IR metrics, bootstrap CIs, QA metrics, Cohen's kappa, Decision Judge
│   ├── router/                     # 11-feature extractor & MLflow-registered LightGBM/LogReg trainer
│   ├── observability/              # Arize Phoenix OpenInference OTLP/HTTP tracer
│   └── api/                        # FastAPI /health and /query endpoints
└── tests/
    ├── unit/                       # 21 offline unit & CI regression tests (83%+ coverage)
    └── integration/                # Docker-backed FastAPI + Phoenix end-to-end test
```

---

## Visual Proofs

### MLflow v2.0 Benchmark Table & Pareto Frontier (n = 450)
![MLflow v2.0 Benchmark Table](docs/images/mlflow_v2_table.png)

### MLflow Frozen Test Comparison & Speed–Recall Pareto Frontier (`n = 450`)
![MLflow v2.0 Pareto Frontier](docs/images/mlflow_v2_pareto.png)

### Neo4j Provenance-Verified Multi-Hop Subgraph
![Neo4j Multi-Hop Subgraph](docs/images/neo4j_multihop_subgraph.png)

### Arize Phoenix OpenInference Waterfall (`mlflow.run_id` Correlated)
![Arize Phoenix Trace Waterfall](docs/images/phoenix_trace_waterfall.png)

---

## Attribution & Licenses
* **Code:** MIT License (`LICENSE`).
* **Datasets:** [MuSiQue](https://huggingface.co/datasets/dgslibisey/MuSiQue) (CC BY 4.0), [2WikiMultihopQA](https://huggingface.co/datasets/framolfese/2WikiMultihopQA) (Apache-2.0), [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) (CC BY-SA 4.0), and [AIR-Bench](https://huggingface.co/datasets/AIR-Bench/qa_news_en) (CC BY 4.0).
* **Infrastructure Note:** Arize Phoenix is source-available under the **Elastic License 2.0** (free to self-host locally via Docker).

