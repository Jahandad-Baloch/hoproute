"""LLM client, deterministic prompt-hash cache, grounded synthesis, and citation verification.

Key entry points: `LLMClient`, `LLMRequestConfig`, `LLMResult`, `PromptCache`.
"""

from hoproute.generation.citations import strip_citations, verify_citations
from hoproute.generation.llm_client import (
    LLMClient,
    LLMRequestConfig,
    LLMResult,
    PromptCache,
)
from hoproute.generation.synthesizer import ClosedBookBaseline, GenerationOutput, GroundedGenerator

__all__ = [
    "ClosedBookBaseline",
    "GenerationOutput",
    "GroundedGenerator",
    "LLMClient",
    "LLMRequestConfig",
    "LLMResult",
    "PromptCache",
    "strip_citations",
    "verify_citations",
]
