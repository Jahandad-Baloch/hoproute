# ADR-001: Use Neo4j Community Edition for the Knowledge Graph Layer

* **Status:** Accepted
* **Date:** December 2026
* **Context:** HopRoute (`src/hoproute/graph/neo4j_store.py`, `src/hoproute/retrieval/graph.py`)

---

## Context

HopRoute requires a persistent, queryable Knowledge Graph over a shared 12,970-chunk multi-hop corpus (`MuSiQue`, `2WikiMultihopQA`, `HotpotQA`) supporting:
* Multi-hop relational traversal (1–2 hops) from query-linked entities to `source_chunk_id` provenance edges (`81,422` grounded triples $\rightarrow$ `48,850` canonical `Entity` nodes and `77,395` `RELATED_TO` edges).
* Full-text + dense embedding hybrid entity linking across entity surface names and merged aliases.
* Idempotent batched ingestion (`MERGE`) with uniqueness constraints and temporal/provenance attributes (`source_chunk_id`, `confidence`, `valid_from`, `valid_to`).

An alternative was modeling entities and edges as adjacency tables in PostgreSQL (using recursive Common Table Expressions / `WITH RECURSIVE`), which is already familiar across other projects in our stack.

## Decision

Adopt **Neo4j Community Edition (`neo4j:2026.10.2`)** accessed via the official Python Bolt driver (`neo4j v6.4.1`) as HopRoute's dedicated graph database.

## Rationale

1. **Native Variable-Hop Path Traversal & Hub Capping:** Expressing 1–2 hop bidirectional traversals with per-node confidence ordering and top-$K$ fan-out slicing (`collect(...)[0..$cap]`) is concise and declarative in Cypher, whereas PostgreSQL recursive CTEs require manual cycle-tracking arrays, multi-join query planning, and separate handling for undirected edge expansion.
2. **Built-In Full-Text Indexing (`Cypher 25 SEARCH`):** Neo4j natively indexes `Entity(canonical_name, aliases_text)` via Lucene-backed fulltext indexes (`entity_name_ft`), enabling `< 20 ms` seed-entity candidate retrieval followed by in-memory cosine rescoring against stored 384-d `Entity.embedding` vectors.
3. **Provenance & Visual Auditability:** Uniqueness constraints (`doc_id_unique`, `chunk_id_unique`, `entity_id_unique`) paired with `UNWIND ... MERGE` ingestion enforce 100% `source_chunk_id` provenance (`77,395 / 77,395` edges), while Neo4j Browser provides immediate visual inspection of multi-hop entity chains.
4. **Empirical Speed:** In `v2.0` frozen `test` evaluation (`n=450`), standalone `graph_only` retrieval achieved **`97.3 ms` p95 latency** (`48.2%` Full-Support@10), and combining Neo4j with Qdrant lifted `Full-Support@10` by **`+10.22` percentage points** (`0.5178` $\rightarrow$ `0.6200`).

## Consequences & Trade-Offs

* **Operational Footprint:** Runs a JVM container alongside Qdrant, MLflow, and Phoenix; requires explicit heap bounds (`NEO4J_server_memory_heap_max__size=1G`) on a 16 GB local workstation.
* **Revisit Trigger:** Reconsider PostgreSQL (or `Apache AGE`) only if deployment constraints strictly mandate single-database consolidation and graph queries remain shallow (`1`-hop) over `< 10,000` edges.