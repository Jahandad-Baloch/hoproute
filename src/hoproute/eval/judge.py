"""Cross-family LLM and OpenRouter Decision-Model judges for Faithfulness and Relevance.

Evaluates generated answers against retrieved context chunks using either chat-based
judges or OpenRouter's single-pass `/api/v1/decisions` probability models
(`nvidia/nemotron-3.5-decision-8b`, `google/gemini-decision-2`), logging continuous
probabilities for threshold tuning and Cohen's kappa human calibration.

Key entry points: `DecisionFaithfulnessJudge`, `FaithfulnessJudge`, `JudgeVerdict`.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from hoproute.contracts.schemas import RetrievedChunk
from hoproute.generation.citations import is_abstention
from hoproute.generation.llm_client import LLMClient, LLMResult, PromptCache

JUDGE_SYSTEM = (
    "You are an impartial RAG faithfulness and relevance judge. Given a question, "
    "context passages, and a model answer, evaluate:\n"
    "1. `faithful`: 1 if every factual claim in the answer is directly supported by the "
    "context passages (or if the answer properly abstains), else 0.\n"
    "2. `relevant`: 1 if the answer directly addresses the question \n"
    "(0 if evasive/wrong/abstained).\n"
    'Return strict JSON: {"faithful": 1, "relevant": 1, "reason": "short justification"}.'
)


class JudgeVerdict(BaseModel):
    faithful: int = Field(ge=0, le=1)
    relevant: int = Field(ge=0, le=1)
    faithful_prob: float = Field(default=1.0, ge=0.0, le=1.0)
    relevant_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""
    judge_model: str = ""
    cost_usd: float = 0.0


class _JudgePayload(BaseModel):
    faithful: int = Field(ge=0, le=1)
    relevant: int = Field(ge=0, le=1)
    reason: str = ""


class FaithfulnessJudge:
    """Cross-family judge wrapping `LLMClient` (use a different model family than generator)."""

    def __init__(self, llm: LLMClient, max_tokens: int = 512) -> None:
        self.llm = llm
        self.max_tokens = max_tokens

    def evaluate(
        self,
        question: str,
        answer: str,
        chunks: list[RetrievedChunk],
    ) -> JudgeVerdict:
        if is_abstention(answer):
            return JudgeVerdict(
                faithful=1,
                relevant=0,
                reason="Abstained safely",
                judge_model="abstention_rule",
            )

        ctx = "\n\n".join(f"[{c.chunk_id}] {c.title}: {c.text}" for c in chunks[:10])
        user_msg = f"Question: {question}\n\nContext:\n{ctx}\n\nAnswer: {answer}"
        parsed, res = self.llm.complete_json_model(
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            schema=_JudgePayload,
            temperature=0.0,
            max_tokens=self.max_tokens,
        )
        return JudgeVerdict(
            faithful=parsed.faithful,
            relevant=parsed.relevant,
            reason=parsed.reason,
            judge_model=res.model,
            cost_usd=0.0 if res.cached else res.cost_usd,
        )


def _extract_noul_prob(item: dict[str, Any]) -> float:
    for key in ("noul", "probability", "score", "value"):
        if key in item and item[key] is not None:
            return float(item[key])
    raise KeyError(f"No probability field found in decision answer: {item}")


def _parse_decision_response(data: dict[str, Any]) -> tuple[float, float]:
    answers = data.get("answers") or data.get("decisions") or {}
    if "faithful" not in answers or "relevant" not in answers:
        raise KeyError(f"Missing 'faithful'/'relevant' in decision response: {data}")
    return _extract_noul_prob(answers["faithful"]), _extract_noul_prob(answers["relevant"])


class DecisionFaithfulnessJudge:
    """Single-pass OpenRouter `/api/v1/decisions` judge returning calibrated probabilities."""

    def __init__(
        self,
        model: str = "nvidia/nemotron-3.5-decision-8b",
        api_key: str = "",
        api_base: str = "https://openrouter.ai/api/v1",
        cache_path: Path | None = None,
        faithful_threshold: float = 0.5,
        relevant_threshold: float = 0.5,
        timeout_s: float = 30.0,
    ) -> None:
        cleaned_key = api_key.strip()
        if not cleaned_key:
            raise ValueError("OPENROUTER_API_KEY is required for DecisionFaithfulnessJudge.")
        self.model = model.removeprefix("openrouter/")
        self.api_key = cleaned_key
        self.endpoint = f"{api_base.rstrip('/')}/decisions"
        self.cache = PromptCache(cache_path) if cache_path else None
        self.faithful_threshold = faithful_threshold
        self.relevant_threshold = relevant_threshold
        self.timeout_s = timeout_s

    def _post_decisions(self, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "X-OpenRouter-Title": "HopRoute",
                "X-OpenRouter-App-Visibility": "hidden",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return dict(json.loads(resp.read().decode("utf-8")))

    def evaluate(
        self,
        question: str,
        answer: str,
        chunks: list[RetrievedChunk],
    ) -> JudgeVerdict:
        if is_abstention(answer):
            return JudgeVerdict(
                faithful=1,
                relevant=0,
                faithful_prob=1.0,
                relevant_prob=0.0,
                reason="Abstained safely",
                judge_model="abstention_rule",
            )

        ctx = "\n\n".join(f"[{c.chunk_id}] {c.title}: {c.text}" for c in chunks[:10])
        state = f"Question: {question}\n\nContext:\n{ctx}\n\nCandidate Answer: {answer}"
        payload = {
            "model": self.model,
            "state": state,
            "questions": {
                "faithful": {
                    "type": "noul",
                    "instructions": (
                        "Is every factual claim and inline [chunk_id] citation in the "
                        "Candidate Answer directly supported by the Context?"
                    ),
                    "criteria": {
                        "true": "All claims in the answer follow directly from the context with "
                        "no unsupported additions.",
                        "false": "Contains claims, entities, or facts not supported by or "
                        "contradicting the context.",
                    },
                },
                "relevant": {
                    "type": "noul",
                    "instructions": (
                        "Does the Candidate Answer directly and concisely answer the Question?"
                    ),
                    "criteria": {
                        "true": "Directly answers what the question asked.",
                        "false": "Evasive, off-topic, or fails to address the question.",
                    },
                },
            },
        }

        cache_msgs = [{"role": "user", "content": json.dumps(payload, sort_keys=True)}]

        if self.cache is not None:
            key = self.cache.make_key(self.model, cache_msgs, 0.0, True, "decision")
            cached = self.cache.get(key)
            if cached is not None:
                data = json.loads(cached.text)
                f_prob, r_prob = _parse_decision_response(data)
                return JudgeVerdict(
                    faithful=1 if f_prob >= self.faithful_threshold else 0,
                    relevant=1 if r_prob >= self.relevant_threshold else 0,
                    faithful_prob=f_prob,
                    relevant_prob=r_prob,
                    reason=f"decision_prob(f={f_prob:.3f}, r={r_prob:.3f})",
                    judge_model=cached.model,
                    cost_usd=0.0,
                )

        data = self._post_decisions(payload)
        f_prob, r_prob = _parse_decision_response(data)
        usage = data.get("usage") or {}
        in_tok = int(usage.get("input_tokens", 0) or 0)
        cost = float(usage.get("cost") or 0.0)
        served_model = str(data.get("model") or self.model)

        if self.cache is not None:
            key = self.cache.make_key(self.model, cache_msgs, 0.0, True, "decision")
            self.cache.put(
                key,
                LLMResult(
                    text=json.dumps(data),
                    model=served_model,
                    cached=False,
                    prompt_tokens=in_tok,
                    cost_usd=cost,
                ),
            )

        return JudgeVerdict(
            faithful=1 if f_prob >= self.faithful_threshold else 0,
            relevant=1 if r_prob >= self.relevant_threshold else 0,
            faithful_prob=f_prob,
            relevant_prob=r_prob,
            reason=f"decision_prob(f={f_prob:.3f}, r={r_prob:.3f})",
            judge_model=served_model,
            cost_usd=cost,
        )
