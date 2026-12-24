"""Deterministic answer-level QA metrics (Exact Match, Token F1) and Cohen's kappa.

Strips inline `[chunk_id]` citations and standard SQuAD/HotpotQA punctuation/articles
before scoring against gold answers and `answer_aliases`.

Key entry points: `exact_match()`, `token_f1()`, `cohens_kappa()`, `normalize_answer()`.
"""

from __future__ import annotations

import re
import string
from collections import Counter

from hoproute.generation.citations import strip_citations

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)


def normalize_answer(text: str) -> str:
    """Standard QA normalization after stripping `[chunk_id]` citation tags."""
    no_cites = strip_citations(text)
    lowered = no_cites.lower()
    no_punc = lowered.translate(str.maketrans("", "", string.punctuation))
    no_articles = _ARTICLES_RE.sub(" ", no_punc)
    return re.sub(r"\s+", " ", no_articles).strip()


def _single_f1(pred_norm: str, gold_norm: str) -> float:
    pred_toks = pred_norm.split()
    gold_toks = gold_norm.split()
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(pred_toks)
    rec = num_same / len(gold_toks)
    return (2.0 * prec * rec) / (prec + rec)


def exact_match(prediction: str, gold: str, aliases: list[str] | None = None) -> float:
    pred_norm = normalize_answer(prediction)
    targets = [gold, *(aliases or [])]
    return 1.0 if any(pred_norm == normalize_answer(t) for t in targets) else 0.0


def token_f1(prediction: str, gold: str, aliases: list[str] | None = None) -> float:
    pred_norm = normalize_answer(prediction)
    targets = [gold, *(aliases or [])]
    return max(_single_f1(pred_norm, normalize_answer(t)) for t in targets)


def cohens_kappa(labels_a: list[int], labels_b: list[int]) -> float:
    """Exact binary/multiclass Cohen's kappa for LLM-as-a-judge human calibration."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Label lists must have identical length.")
    n = len(labels_a)
    if n == 0:
        raise ValueError("Cannot compute Cohen's kappa on empty lists.")

    observed = sum(1 for a, b in zip(labels_a, labels_b, strict=True) if a == b) / n
    counts_a = Counter(labels_a)
    counts_b = Counter(labels_b)
    classes = set(counts_a) | set(counts_b)
    expected = sum((counts_a[c] / n) * (counts_b[c] / n) for c in classes)
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)
