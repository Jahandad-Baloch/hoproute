# ADR-004: Use Parameterized Cypher 25 Templates with Degree Caps Instead of Text-to-Cypher

* **Status:** Accepted
* **Date:** December 2026
* **Context:** HopRoute (`src/hoproute/retrieval/graph.py`)

---

## Context

GraphRAG systems commonly use an LLM at query time to translate natural-language questions into open-ended Cypher queries (`Text2Cypher`). While flexible, Text2Cypher introduces three production risks over a 48,850-entity / 77,395-edge graph extracted from noisy encyclopedic text:
1. **Latency & Cost:** Every query pays an extra LLM generation call before graph lookup even begins.
2. **Schema & Syntax Brittleness:** Minor entity-name mismatches, unescaped punctuation (e.g., `"The Family Honor (1917 Film)"`), or deprecated procedure calls cause runtime failures.
3. **Unbounded Hub Explosion:** An unconstrained `MATCH (e)-[*1..3]-()` on high-degree entities (e.g., `"United States"`, `"China"`) can blow up memory and tail latency.

## Decision

Implement `GraphRetriever` using **deterministic query keyphrase extraction + Lucene-escaped Cypher 25 `SEARCH` fulltext linking + cosine entity rescoring + parameterized 1–2 hop Cypher templates with explicit per-hop degree caps (`max_neighbors_per_hop=25`)**, rejecting free-form LLM Text2Cypher.

## Rationale

1. **Sub-100ms Graph Retrieval:** Eliminating query-time LLM generation keeps `graph_only` **`p95` latency at `97.3 ms`** on `test` (`n=450`) and unreranked `hybrid` at **`205.4 ms` p95**.
2. **Security & Determinism:** All user input is bound exclusively as Cypher parameters (`$lucene_q`, `$seed_ids`, `$n1_ids`, `$cap`) with Lucene special characters escaped (`escape_lucene()`), eliminating Cypher injection and schema-hallucination failures.
3. **Neo4j 2026 Compatibility & Bounded Fan-Out:** Uses Neo4j `2026.10.2`'s non-deprecated `CYPHER 25 MATCH (node:Entity) SEARCH node IN FULLTEXT INDEX entity_name_ft ...` syntax, sorts edges by `r.confidence DESC`, and caps neighbors per hop (`[0..$cap]`) while ranking recovered `source_chunk_id`s by hop-decayed path accumulation.

## Consequences & Trade-Offs

* **Limited Analytical Aggregation:** Parameterized hop templates cannot answer global counting/aggregation queries (e.g., *"How many entities in Neo4j were born in France?"*).
* **2-Hop Reachability Ceiling:** Capping `max_hops=2` keeps `p95` under `100 ms`, but contributed to lower `Full-Support@10` on 3–4 hop `MuSiQue` chains (`0.1739` on `dev` `3plus_hop` vs. `0.9135` on `2_hop`) whenever an intermediate bridge entity is not linked directly from the query.
* **Revisit Trigger:** Introduce a read-only, schema-constrained `Text2Cypher` route (or `max_hops=3` with tighter beam pruning) only if global graph aggregations or 4-hop path recall become primary product requirements.