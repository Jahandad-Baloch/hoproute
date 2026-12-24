"""Low-latency feature extraction for the HopRoute learned query router.

Computes lexical complexity, bridge/comparison linguistic markers, named entity
mentions, and hop indicators in < 1 ms without invoking an LLM.

Key entry points: `extract_query_features()`, `FEATURE_NAMES`.
"""

from __future__ import annotations

import re

FEATURE_NAMES = [
    "char_length",
    "token_count",
    "avg_token_len",
    "has_superlative",
    "has_comparison",
    "has_bridge_cue",
    "has_temporal_cue",
    "capitalized_spans_count",
    "question_word_type",  # 0: other, 1: who/whom, 2: where, 3: when, 4: which/what
    "numeric_tokens_count",
    "coordination_count",
]

_COMPARISON_WORDS = frozenset(
    {"both", "same", "older", "younger", "earlier", "later", "share", "either"}
)
_BRIDGE_CUES = frozenset(
    {"where", "which", "whose", "whom", "father", "mother", "director", "screenwriter", "born"}
)
_TEMPORAL_WORDS = frozenset(
    {"when", "year", "date", "period", "during", "era", "started", "became"}
)
_SUPERLATIVES = frozenset(
    {"largest", "most", "highest", "first", "oldest", "youngest", "best", "greatest"}
)
_CAP_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")


def extract_query_features(query: str) -> list[float]:
    """Extract numeric feature vector for a query string."""
    text = query.strip()
    tokens = [t.lower().strip("?,.!'\"") for t in text.split() if t.strip()]
    n_tokens = max(1, len(tokens))

    char_len = float(len(text))
    token_cnt = float(n_tokens)
    avg_tok_len = char_len / token_cnt

    tok_set = set(tokens)
    has_super = 1.0 if bool(tok_set & _SUPERLATIVES) else 0.0
    has_comp = 1.0 if bool(tok_set & _COMPARISON_WORDS) else 0.0
    has_bridge = 1.0 if bool(tok_set & _BRIDGE_CUES) else 0.0
    has_temporal = 1.0 if bool(tok_set & _TEMPORAL_WORDS) else 0.0

    cap_spans = _CAP_RE.findall(text)
    cap_count = float(len(cap_spans))

    q_word = tokens[0] if tokens else ""
    if q_word in ("who", "whom"):
        q_type = 1.0
    elif q_word == "where":
        q_type = 2.0
    elif q_word == "when":
        q_type = 3.0
    elif q_word in ("which", "what"):
        q_type = 4.0
    else:
        q_type = 0.0

    num_count = float(sum(1 for t in tokens if t.isdigit() or any(c.isdigit() for c in t)))
    coord_count = float(sum(1 for t in tokens if t in ("and", "or", "while", "as")))

    return [
        char_len,
        token_cnt,
        avg_tok_len,
        has_super,
        has_comp,
        has_bridge,
        has_temporal,
        cap_count,
        q_type,
        num_count,
        coord_count,
    ]
