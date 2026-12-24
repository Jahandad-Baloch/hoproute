"""Two-stage entity resolution: normalized alias grouping + blocked cosine merging.

Resolves surface entity mentions from `VerifiedTriple`s into canonical `ResolvedEntity`
nodes and provenance-complete `ResolvedEdge`s while avoiding O(N^2) RAM blowups.

Key entry points: `TwoStageEntityResolver`, `ResolvedEntity`, `ResolvedEdge`.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict

import numpy as np
from pydantic import BaseModel, Field

from hoproute.contracts.schemas import VerifiedTriple
from hoproute.ingestion.grounding import normalize_surface
from hoproute.vector.encoders import DenseEncoderProtocol

_ARTICLE_PREFIX_RE = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)


def canonical_key(name: str) -> str:
    norm = normalize_surface(name)
    return _ARTICLE_PREFIX_RE.sub("", norm).strip() or norm


def make_entity_id(canonical_name: str) -> str:
    digest = hashlib.sha256(canonical_key(canonical_name).encode("utf-8")).hexdigest()[:16]
    return f"ent_{digest}"


class ResolvedEntity(BaseModel):
    entity_id: str
    canonical_name: str
    aliases: list[str] = Field(default_factory=list)
    entity_type: str = "Entity"
    embedding: list[float] = Field(default_factory=list)


class ResolvedEdge(BaseModel):
    source_entity_id: str
    target_entity_id: str
    relation_type: str
    source_chunk_id: str
    confidence: float
    valid_from: str | None = None
    valid_to: str | None = None


class _DisjointSet:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


class TwoStageEntityResolver:
    """Resolve surface mentions using Stage 1 exact aliases and Stage 2 cosine merging."""

    def __init__(
        self,
        encoder: DenseEncoderProtocol | None = None,
        similarity_threshold: float = 0.90,
        batch_size: int = 32,
    ) -> None:
        self.encoder = encoder
        self.similarity_threshold = similarity_threshold
        self.batch_size = batch_size

    def resolve(
        self, triples: list[VerifiedTriple]
    ) -> tuple[list[ResolvedEntity], list[ResolvedEdge], dict[str, set[str]]]:
        """Resolve triples into deduplicated entities, edges, and chunk->entity mentions."""
        if not triples:
            return [], [], {}

        # Stage 1: Exact normalized-key grouping
        surface_groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for t in triples:
            surface_groups[canonical_key(t.subject)].append((t.subject, t.subject_type))
            surface_groups[canonical_key(t.object)].append((t.object, t.object_type))

        keys = sorted(k for k in surface_groups if k)
        rep_names: list[str] = []
        rep_types: list[str] = []
        rep_aliases: list[set[str]] = []

        for k in keys:
            mentions = surface_groups[k]
            # Prefer longest/most capitalized surface form as display canonical name
            best_name = max(
                (m[0] for m in mentions), key=lambda s: (sum(c.isupper() for c in s), len(s))
            )
            best_type = mentions[0][1]
            rep_names.append(best_name)
            rep_types.append(best_type)
            rep_aliases.append({m[0] for m in mentions})

        # Stage 2: Blocked dense embedding similarity merge (shared token blocking)
        dsu = _DisjointSet(len(keys))
        vecs_arr: np.ndarray | None = None

        if self.encoder is not None and len(keys) > 1:
            all_vecs: list[list[float]] = []
            for start in range(0, len(rep_names), self.batch_size):
                all_vecs.extend(
                    self.encoder.embed_passages(
                        rep_names[start : start + self.batch_size],
                        batch_size=self.batch_size,
                    )
                )
            vecs_arr = np.asarray(all_vecs, dtype=np.float32)
            norms = np.linalg.norm(vecs_arr, axis=1, keepdims=True)
            norms = np.where(norms == 0.0, 1.0, norms)
            vecs_arr = vecs_arr / norms

            token_blocks: dict[str, list[int]] = defaultdict(list)
            for idx, k in enumerate(keys):
                for tok in k.split():
                    if len(tok) >= 3:
                        token_blocks[tok].append(idx)

            for bucket in token_blocks.values():
                if len(bucket) < 2 or len(bucket) > 80:
                    continue
                sub = vecs_arr[bucket]
                sim_mat = sub @ sub.T
                for i in range(len(bucket)):
                    for j in range(i + 1, len(bucket)):
                        if float(sim_mat[i, j]) >= self.similarity_threshold:
                            dsu.union(bucket[i], bucket[j])

        # Build merged canonical entities
        clusters: dict[int, list[int]] = defaultdict(list)
        for idx in range(len(keys)):
            clusters[dsu.find(idx)].append(idx)

        key_to_entity_id: dict[str, str] = {}
        entities: list[ResolvedEntity] = []
        for member_idxs in clusters.values():
            merged_aliases: set[str] = set()
            for idx in member_idxs:
                merged_aliases.update(rep_aliases[idx])

            canonical_name = max(
                (rep_names[i] for i in member_idxs),
                key=lambda s: (sum(c.isupper() for c in s), len(s)),
            )
            ent_id = make_entity_id(canonical_name)
            emb = (
                [float(x) for x in vecs_arr[member_idxs[0]].tolist()]
                if vecs_arr is not None
                else []
            )
            for idx in member_idxs:
                key_to_entity_id[keys[idx]] = ent_id

            entities.append(
                ResolvedEntity(
                    entity_id=ent_id,
                    canonical_name=canonical_name,
                    aliases=sorted(merged_aliases),
                    entity_type=rep_types[member_idxs[0]],
                    embedding=emb,
                )
            )

        # Remap triples to resolved entity IDs & collect chunk->entity MENTIONS
        chunk_mentions: dict[str, set[str]] = defaultdict(set)
        edge_dedupe: dict[tuple[str, str, str, str], ResolvedEdge] = {}

        for t in triples:
            src_id = key_to_entity_id.get(canonical_key(t.subject))
            tgt_id = key_to_entity_id.get(canonical_key(t.object))
            if not src_id or not tgt_id or src_id == tgt_id:
                continue

            chunk_mentions[t.source_chunk_id].add(src_id)
            chunk_mentions[t.source_chunk_id].add(tgt_id)

            ekey = (src_id, tgt_id, t.relation, t.source_chunk_id)
            existing = edge_dedupe.get(ekey)
            if existing is None or t.confidence > existing.confidence:
                edge_dedupe[ekey] = ResolvedEdge(
                    source_entity_id=src_id,
                    target_entity_id=tgt_id,
                    relation_type=t.relation,
                    source_chunk_id=t.source_chunk_id,
                    confidence=t.confidence,
                    valid_from=t.valid_from,
                    valid_to=t.valid_to,
                )

        return entities, list(edge_dedupe.values()), dict(chunk_mentions)
