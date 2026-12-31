"""Closed-book baseline and citation-grounded RAG answer generator with abstention.

Key entry points: `ClosedBookBaseline`, `GroundedGenerator`, `GenerationOutput`.
"""

from __future__ import annotations

from dataclasses import dataclass

from hoproute.contracts.schemas import CitationCheckResult, RetrievedChunk
from hoproute.generation.citations import is_abstention, verify_citations
from hoproute.generation.llm_client import LLMClient

CLOSED_BOOK_SYSTEM = (
    "Answer the multi-hop question concisely with just the direct factual answer "
    "(e.g., a name, date, yes/no, or short phrase). If you do not know, reply with "
    "`ABSTAIN: insufficient evidence`."
)

GROUNDED_SYSTEM = (
    "You are a factual question-answering assistant. Answer the question using ONLY the "
    "provided context passages.\n"
    "Rules:\n"
    "1. Give a concise direct answer (a name, date, number, yes/no, or short phrase) "
    "followed immediately by inline citations using the exact bracketed chunk IDs, e.g., "
    "`Montreal [c4b4683a968dd016]`.\n"
    "2. Never invent information or cite chunk IDs not in the context.\n"
    "3. If any intermediate hop/entity is missing, or the context lacks the requested "
    "answer type (e.g., asking 'How many' with no count present), reply strictly with: "
    "`ABSTAIN: insufficient evidence`."
)


@dataclass(frozen=True, slots=True)
class GenerationOutput:
    answer: str
    abstained: bool
    citation_check: CitationCheckResult
    model: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    cached: bool


class ClosedBookBaseline:
    """Zero-context LLM baseline measuring parametric memory on public benchmarks."""

    def __init__(self, llm: LLMClient, max_tokens: int = 256) -> None:
        self.llm = llm
        self.max_tokens = max_tokens

    def generate(self, query: str) -> GenerationOutput:
        res = self.llm.complete(
            messages=[
                {"role": "system", "content": CLOSED_BOOK_SYSTEM},
                {"role": "user", "content": f"Question: {query}"},
            ],
            temperature=0.0,
            max_tokens=self.max_tokens,
            json_mode=False,
        )
        abstained = is_abstention(res.text)
        return GenerationOutput(
            answer=res.text,
            abstained=abstained,
            citation_check=CitationCheckResult(citation_precision=1.0, passed=True),
            model=res.model,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            cost_usd=0.0 if res.cached else res.cost_usd,
            cached=res.cached,
        )


class GroundedGenerator:
    """Generates citation-verified answers strictly from retrieved chunks."""

    def __init__(
        self,
        llm: LLMClient,
        max_context_chunks: int = 10,
        max_tokens: int = 384,
        min_top_score: float | None = None,
    ) -> None:
        self.llm = llm
        self.max_context_chunks = max_context_chunks
        self.max_tokens = max_tokens
        self.min_top_score = min_top_score

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> GenerationOutput:
        selected = chunks[: self.max_context_chunks]
        if not selected or (
            self.min_top_score is not None and max(c.score for c in selected) < self.min_top_score
        ):
            msg = "ABSTAIN: insufficient evidence"
            return GenerationOutput(
                answer=msg,
                abstained=True,
                citation_check=CitationCheckResult(citation_precision=1.0, passed=True),
                model="abstention_gate",
                prompt_tokens=0,
                completion_tokens=0,
                cost_usd=0.0,
                cached=True,
            )

        context_blocks = [f"[{c.chunk_id}] Title: {c.title}\n{c.text}" for c in selected]
        user_msg = (
            "Context passages:\n\n" + "\n\n".join(context_blocks) + f"\n\nQuestion: {query}\n\n"
            "Direct answer (append the source [chunk_id] citation in brackets):"
        )

        res = self.llm.complete(
            messages=[
                {"role": "system", "content": GROUNDED_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            max_tokens=self.max_tokens,
            json_mode=False,
        )
        abstained = is_abstention(res.text)
        cit_check = verify_citations(res.text, selected, require_citation_when_answered=True)
        return GenerationOutput(
            answer=res.text,
            abstained=abstained,
            citation_check=cit_check,
            model=res.model,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            cost_usd=0.0 if res.cached else res.cost_usd,
            cached=res.cached,
        )
