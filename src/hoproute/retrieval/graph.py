# src/hoproute/retrieval/graph.py
"""Parameterized Neo4j Cypher `GraphRetriever` with Lucene-safe entity linking and hub caps.

Links query keyphrases via Neo4j's fulltext index (with optional dense cosine rescoring),
expands 1-2 hops under explicit degree caps to prevent supernode blowups, and ranks
source provenance chunks into `RetrievedChunk` contracts.

Key entry points: `GraphRetriever`, `extract_query_candidates()`, `escape_lucene()`.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

import numpy as np

from hoproute.contracts.schemas import RetrievalMode, RetrievedChunk
from hoproute.graph.neo4j_store import Neo4jGraphStore
from hoproute.vector.encoders import DenseEncoderProtocol

_LUCENE_SPECIAL_RE = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')
_CAP_SPAN_RE = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9'.-]*(?:\s+(?:of|the|and|for|in|de|van|von|[A-Z][A-Za-z0-9'.-]*))*)\b"
)
_WORD_RE = re.compile(r"[A-Za-z0-9]{3,}")
_QUERY_STOPWORDS = frozenset(
    {
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "how",
        "did",
        "does",
        "do",
        "was",
        "were",
        "are",
        "is",
        "the",
        "and",
        "both",
        "same",
        "located",
        "born",
        "city",
        "state",
        "country",
        "name",
        "film",
        "or",
        "not",
        "nor",
        "in",
        "on",
        "at",
        "of",
        "to",
        "for",
        "by",
        "from",
        "with",
        "as",
        "can",
        "has",
        "have",
        "had",
        "there",
        "their",
        "this",
        "that",
        "many",
        "much",
        "share",
        "border",
    }
)


def escape_lucene(text: str) -> str:
    return _LUCENE_SPECIAL_RE.sub(r"\\\1", text).strip()


def extract_query_candidates(query: str) -> list[str]:
    """Extract capitalized entity spans + non-stopword content terms for seed linking."""
    cleaned_q = re.sub("['\u2019]s\\b", "", query)
    spans = [s.strip() for s in _CAP_SPAN_RE.findall(cleaned_q) if len(s.strip()) >= 2]
    words = [
        w for w in _WORD_RE.findall(cleaned_q) if w.lower() not in _QUERY_STOPWORDS and len(w) >= 3
    ]
    seen: set[str] = set()
    ordered: list[str] = []
    for cand in [*spans, *words]:
        low = cand.lower()
        if low not in seen and low not in _QUERY_STOPWORDS:
            seen.add(low)
            ordered.append(cand)
    return ordered[:10]


class GraphRetriever:
    """Safe parameterized 1-2 hop Neo4j graph retriever (no free-form text-to-Cypher)."""

    def __init__(
        self,
        graph_store: Neo4jGraphStore,
        encoder: DenseEncoderProtocol | None = None,
        max_hops: int = 2,
        max_seed_entities: int = 5,
        max_neighbors_per_hop: int = 25,
    ) -> None:
        if max_hops not in (1, 2):
            raise ValueError("max_hops must be 1 or 2.")
        self.graph_store = graph_store
        self.encoder = encoder
        self.max_hops = max_hops
        self.max_seed_entities = max_seed_entities
        self.max_neighbors_per_hop = max_neighbors_per_hop

    @property
    def name(self) -> str:
        return RetrievalMode.GRAPH

    def _link_seed_entities(self, query: str) -> list[tuple[str, float]]:
        candidates = extract_query_candidates(query)
        escaped = [escape_lucene(c) for c in candidates if escape_lucene(c)]
        if not escaped:
            return []

        lucene_q = " OR ".join(f'"{c}"^2 OR {c}' for c in escaped[:8])

        cypher = """
        CYPHER 25
        MATCH (node:Entity)
        SEARCH node IN ( FULLTEXT INDEX entity_name_ft FOR $lucene_q LIMIT 20 ) SCORE AS score
        RETURN node.entity_id AS entity_id,
               node.canonical_name AS canonical_name,
               node.embedding AS embedding,
               score
        """

        with self.graph_store.driver.session(database=self.graph_store.database) as session:
            rows = [dict(r) for r in session.run(cypher, lucene_q=lucene_q)]

        if not rows:
            return []

        q_emb: np.ndarray | None = None
        if self.encoder is not None:
            q_vec = np.asarray(self.encoder.embed_query(query), dtype=np.float32)
            norm = float(np.linalg.norm(q_vec)) or 1.0
            q_emb = q_vec / norm

        scored: list[tuple[str, float]] = []
        for r in rows:
            ft_score = float(r["score"])
            ent_emb = r.get("embedding")
            cos = 0.0
            if q_emb is not None and isinstance(ent_emb, list) and len(ent_emb) == len(q_emb):
                e_vec = np.asarray(ent_emb, dtype=np.float32)
                e_norm = float(np.linalg.norm(e_vec)) or 1.0
                cos = float(np.dot(q_emb, e_vec / e_norm))
            combined = ft_score + (2.0 * max(0.0, cos))
            scored.append((str(r["entity_id"]), combined))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[: self.max_seed_entities]

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievedChunk]:
        seeds = self._link_seed_entities(query)
        if not seeds:
            return []

        seed_scores = dict(seeds)
        seed_ids = [s[0] for s in seeds]

        chunk_scores: dict[str, float] = defaultdict(float)
        chunk_entities: dict[str, set[str]] = defaultdict(set)
        chunk_min_hop: dict[str, int] = {}

        # Hop 0: Direct MENTIONS from linked seed entities
        mentions_cypher = """
        UNWIND $seed_ids AS sid
        MATCH (c:Chunk)-[:MENTIONS]->(e:Entity {entity_id: sid})
        RETURN sid AS seed_id, c.chunk_id AS chunk_id, e.entity_id AS entity_id
        LIMIT $limit
        """
        # Hop 1: Degree-capped 1-hop RELATED_TO edges
        hop1_cypher = """
        UNWIND $seed_ids AS sid
        MATCH (s:Entity {entity_id: sid})-[r:RELATED_TO]-(n1:Entity)
        WITH sid, s, r, n1
        ORDER BY r.confidence DESC
        WITH sid, collect({r: r, n1: n1})[0..$cap] AS neighs
        UNWIND neighs AS item
        RETURN sid AS seed_id,
               item.r.source_chunk_id AS chunk_id,
               item.r.confidence AS conf,
               item.n1.entity_id AS neighbor_id
        """
        # Hop 2: Degree-capped 2-hop bridge expansion
        hop2_cypher = """
        UNWIND $n1_ids AS nid
        MATCH (n1:Entity {entity_id: nid})-[r2:RELATED_TO]-(n2:Entity)
        WITH nid, r2, n2
        ORDER BY r2.confidence DESC
        WITH nid, collect({r2: r2, n2: n2})[0..$cap] AS neighs
        UNWIND neighs AS item
        RETURN nid AS via_id,
               item.r2.source_chunk_id AS chunk_id,
               item.r2.confidence AS conf,
               item.n2.entity_id AS neighbor_id
        """

        n1_seed_map: dict[str, float] = {}
        with self.graph_store.driver.session(database=self.graph_store.database) as session:
            for row in session.run(
                mentions_cypher, seed_ids=seed_ids, limit=self.max_neighbors_per_hop * 3
            ):
                cid = str(row["chunk_id"])
                sid = str(row["seed_id"])
                chunk_scores[cid] += seed_scores[sid] * 1.0
                chunk_entities[cid].add(str(row["entity_id"]))
                chunk_min_hop[cid] = min(chunk_min_hop.get(cid, 0), 0)

            for row in session.run(hop1_cypher, seed_ids=seed_ids, cap=self.max_neighbors_per_hop):
                cid = str(row["chunk_id"])
                sid = str(row["seed_id"])
                nid = str(row["neighbor_id"])
                conf = float(row["conf"] or 0.5)
                score = seed_scores[sid] * conf * 0.85
                chunk_scores[cid] += score
                chunk_entities[cid].add(sid)
                chunk_entities[cid].add(nid)
                chunk_min_hop[cid] = min(chunk_min_hop.get(cid, 1), 1)
                if nid not in seed_scores:
                    n1_seed_map[nid] = max(n1_seed_map.get(nid, 0.0), score)

            if self.max_hops >= 2 and n1_seed_map:
                top_n1 = sorted(n1_seed_map.items(), key=lambda x: x[1], reverse=True)[
                    : self.max_neighbors_per_hop
                ]
                n1_ids = [x[0] for x in top_n1]
                for row in session.run(
                    hop2_cypher, n1_ids=n1_ids, cap=max(10, self.max_neighbors_per_hop // 2)
                ):
                    cid = str(row["chunk_id"])
                    via_id = str(row["via_id"])
                    nid = str(row["neighbor_id"])
                    conf = float(row["conf"] or 0.5)
                    chunk_scores[cid] += n1_seed_map[via_id] * conf * 0.55
                    chunk_entities[cid].add(via_id)
                    chunk_entities[cid].add(nid)
                    chunk_min_hop[cid] = min(chunk_min_hop.get(cid, 2), 2)

            if not chunk_scores:
                return []

            ranked_cids = sorted(chunk_scores, key=lambda c: chunk_scores[c], reverse=True)[:top_k]
            hydrate_cypher = """
            UNWIND $cids AS cid
            MATCH (c:Chunk {chunk_id: cid})
            RETURN c.chunk_id AS chunk_id, c.title AS title, c.text AS text
            """
            chunk_rows: dict[str, dict[str, Any]] = {
                str(r["chunk_id"]): dict(r) for r in session.run(hydrate_cypher, cids=ranked_cids)
            }

        results: list[RetrievedChunk] = []
        for rank, cid in enumerate(ranked_cids, start=1):
            meta_row = chunk_rows.get(cid)
            if meta_row is None:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    title=str(meta_row["title"]),
                    text=str(meta_row["text"]),
                    score=float(chunk_scores[cid]),
                    retrieval_method=RetrievalMode.GRAPH,
                    rank=rank,
                    entity_ids=sorted(chunk_entities[cid]),
                    metadata={"min_hop": chunk_min_hop.get(cid, 1)},
                )
            )
        return results
