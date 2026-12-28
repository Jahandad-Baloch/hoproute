# ADR-002: Use Qdrant + FastEmbed ONNX as a Dedicated Hybrid Vector Store Instead of Neo4j Vector Indexes

* **Status:** Accepted
* **Date:** December 2026
* **Context:** HopRoute (`src/hoproute/vector/encoders.py`, `src/hoproute/vector/qdrant_store.py`)

---

## Context

Neo4j `2026.x` includes built-in HNSW vector indexes (powered by Apache Lucene) capable of cosine/Euclidean similarity search on node properties. Storing embeddings exclusively inside Neo4j would eliminate a container from `docker-compose.yml`.

However, HopRoute targets **Search & Retrieval Engineering** depth: comparing dense bi-encoders (`granite-embedding-small-english-r2` vs. `Qwen3-Embedding-0.6B-Q`), lexical/neural sparse retrieval (`Qdrant/bm25` vs. `Splade_PP_en_v1`), Reciprocal Rank Fusion (RRF), and fast offline CI regression testing.

## Decision

Deploy **Qdrant (`qdrant/qdrant:v1.20.3`)** paired with **FastEmbed ONNX (`fastembed v0.9.1`, `onnxruntime v1.32.0`)** as a dedicated multi-vector database (`hoproute_chunks_prod`), decoupled from Neo4j and joined via deterministic `chunk_id`s.

## Rationale

1. **Native Multi-Vector Hybrid Search (Dense + Neural Sparse + RRF):** Qdrant natively stores named `"dense"` (`384`-d cosine) and `"sparse"` (`SPLADE++` / `BM25`) vectors on the same point—automatically applying `Modifier.IDF` for `Qdrant/bm25` and `Modifier.NONE` for learned sparse encoders (`Splade_PP_en_v1`)—and executes server-side `Prefetch` + `Fusion.RRF` in a single `query_points()` call.
2. **Measured Retrieval Uplift from Neural Sparse:** `dev` ablations (`n=150`) proved `prithivida/Splade_PP_en_v1` beat `Qdrant/bm25` by **`+7.56` pts `Recall@10`** (`0.7350` vs. `0.6594`) at `74.9–81.3 ms` p95, turning RRF into an additive fusion signal (`0.7544` vs. `0.7161`/`0.7350` in Profile B) rather than pulling dense search down.
3. **Lightweight ONNX Runtime & Zero-Docker CI:** FastEmbed runs ungated Apache-2.0 models on CPU via ONNX Runtime (`enable_cpu_mem_arena=False` keeps indexing inside 10 GB WSL RAM), and `QdrantClient(":memory:")` runs the entire hybrid RRF + rerank regression gate in **`< 3 seconds`** in GitHub Actions with zero Docker containers.
4. **Idempotent Cross-DB Provenance:** Deterministic `uuid5` point IDs (`chunk_id_to_point_id`) plus a `KEYWORD` payload index on `chunk_id` keep Qdrant and Neo4j upserts 100% idempotent and filter-composable.

## Consequences & Trade-Offs

* **Dual-Index Synchronization:** Corpus ingestion must populate both Qdrant and Neo4j (`scripts/upsert_precomputed.py` + `scripts/ingest.py`), and `QdrantClient(":memory:")` emits payload-index warnings unless guarded (`enable_payload_indexes=False` in tests).
* **Revisit Trigger:** Consolidate vector search into Neo4j only if sparse neural retrieval (`SPLADE++`), server-side RRF, and `:memory:` unit testing are no longer required.