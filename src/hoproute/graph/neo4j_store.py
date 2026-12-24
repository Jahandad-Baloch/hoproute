"""Idempotent Neo4j knowledge graph store with constraints, fulltext index, and provenance audit.

Manages `Document`, `Chunk`, and `Entity` nodes alongside `CONTAINS`, `MENTIONS`, and
`RELATED_TO` edges, guaranteeing 100% `source_chunk_id` provenance on relational edges.

Key entry points: `Neo4jGraphStore`.
"""

from __future__ import annotations

from typing import Any, LiteralString

from neo4j import Driver, GraphDatabase

from hoproute.contracts.schemas import CorpusChunk
from hoproute.ingestion.resolver import ResolvedEdge, ResolvedEntity


class Neo4jGraphStore:
    """Batched, idempotent Neo4j Bolt store (`MERGE` semantics)."""

    def __init__(self, driver: Driver, database: str = "neo4j") -> None:
        self.driver = driver
        self.database = database

    @classmethod
    def from_uri(
        cls,
        uri: str,
        user: str,
        password: str,
        database: str = "neo4j",
    ) -> Neo4jGraphStore:
        driver = GraphDatabase.driver(uri, auth=(user, password))
        return cls(driver=driver, database=database)

    def close(self) -> None:
        self.driver.close()

    def verify_connectivity(self) -> None:
        self.driver.verify_connectivity()

    def ensure_schema(self) -> None:
        statements: list[LiteralString] = [
            "CREATE CONSTRAINT doc_id_unique IF NOT EXISTS "
            "FOR (d:Document) REQUIRE d.doc_id IS UNIQUE",
            "CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS "
            "FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE",
            "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS "
            "FOR (e:Entity) REQUIRE e.entity_id IS UNIQUE",
            "CREATE INDEX entity_name_idx IF NOT EXISTS FOR (e:Entity) ON (e.canonical_name)",
            "CREATE FULLTEXT INDEX entity_name_ft IF NOT EXISTS "
            "FOR (e:Entity) ON EACH [e.canonical_name, e.aliases_text]",
        ]
        with self.driver.session(database=self.database) as session:
            for stmt in statements:
                session.run(stmt)

    def clear_graph(self) -> None:
        with self.driver.session(database=self.database) as session:
            session.run("MATCH (n) DETACH DELETE n")

    def upsert_chunks(self, chunks: list[CorpusChunk], batch_size: int = 250) -> int:
        if not chunks:
            return 0
        cypher = """
        UNWIND $rows AS row
        MERGE (d:Document {doc_id: row.doc_id})
        ON CREATE SET d.title = row.title
        MERGE (c:Chunk {chunk_id: row.chunk_id})
        SET c.title = row.title,
            c.text = row.text,
            c.source_datasets = row.source_datasets
        MERGE (d)-[:CONTAINS]->(c)
        """
        total = 0
        with self.driver.session(database=self.database) as session:
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start : start + batch_size]
                rows = [
                    {
                        "doc_id": f"doc::{c.title.lower().strip()}",
                        "chunk_id": c.chunk_id,
                        "title": c.title,
                        "text": c.text,
                        "source_datasets": c.source_datasets,
                    }
                    for c in batch
                ]
                session.run(cypher, rows=rows)
                total += len(rows)
        return total

    def upsert_entities(self, entities: list[ResolvedEntity], batch_size: int = 250) -> int:
        if not entities:
            return 0
        cypher = """
        UNWIND $rows AS row
        MERGE (e:Entity {entity_id: row.entity_id})
        SET e.canonical_name = row.canonical_name,
            e.aliases = row.aliases,
            e.aliases_text = row.aliases_text,
            e.entity_type = row.entity_type,
            e.embedding = row.embedding
        """
        total = 0
        with self.driver.session(database=self.database) as session:
            for start in range(0, len(entities), batch_size):
                batch = entities[start : start + batch_size]
                rows = [
                    {
                        "entity_id": e.entity_id,
                        "canonical_name": e.canonical_name,
                        "aliases": e.aliases,
                        "aliases_text": " | ".join(e.aliases),
                        "entity_type": e.entity_type,
                        "embedding": e.embedding,
                    }
                    for e in batch
                ]
                session.run(cypher, rows=rows)
                total += len(rows)
        return total

    def upsert_mentions(self, chunk_mentions: dict[str, set[str]], batch_size: int = 500) -> int:
        pairs = [
            {"chunk_id": cid, "entity_id": eid}
            for cid, eids in chunk_mentions.items()
            for eid in eids
        ]
        if not pairs:
            return 0
        cypher = """
        UNWIND $rows AS row
        MATCH (c:Chunk {chunk_id: row.chunk_id})
        MATCH (e:Entity {entity_id: row.entity_id})
        MERGE (c)-[:MENTIONS]->(e)
        """
        total = 0
        with self.driver.session(database=self.database) as session:
            for start in range(0, len(pairs), batch_size):
                batch = pairs[start : start + batch_size]
                session.run(cypher, rows=batch)
                total += len(batch)
        return total

    def upsert_edges(self, edges: list[ResolvedEdge], batch_size: int = 250) -> int:
        if not edges:
            return 0
        cypher = """
        UNWIND $rows AS row
        MATCH (src:Entity {entity_id: row.source_entity_id})
        MATCH (tgt:Entity {entity_id: row.target_entity_id})
        MERGE (src)-[r:RELATED_TO {
            relation_type: row.relation_type,
            source_chunk_id: row.source_chunk_id
        }]->(tgt)
        SET r.confidence = row.confidence,
            r.valid_from = row.valid_from,
            r.valid_to = row.valid_to
        """
        total = 0
        with self.driver.session(database=self.database) as session:
            for start in range(0, len(edges), batch_size):
                batch = edges[start : start + batch_size]
                rows = [e.model_dump() for e in batch]
                session.run(cypher, rows=rows)
                total += len(rows)
        return total

    def audit_stats(self) -> dict[str, Any]:
        query = """
        RETURN COUNT { (:Chunk) } AS chunks,
               COUNT { (:Entity) } AS entities,
               COUNT { ()-[:RELATED_TO]->() } AS total_edges,
               COUNT {
                   ()-[r:RELATED_TO]->()
                   WHERE r.source_chunk_id IS NOT NULL AND r.source_chunk_id <> ''
               } AS edges_with_provenance
        """
        with self.driver.session(database=self.database) as session:
            rec = session.run(query).single()
        if rec is None:
            return {"chunks": 0, "entities": 0, "total_edges": 0, "provenance_coverage": 1.0}
        total_edges = int(rec["total_edges"])
        with_prov = int(rec["edges_with_provenance"])
        return {
            "chunks": int(rec["chunks"]),
            "entities": int(rec["entities"]),
            "total_edges": total_edges,
            "edges_with_provenance": with_prov,
            "provenance_coverage": (with_prov / total_edges) if total_edges > 0 else 1.0,
        }
