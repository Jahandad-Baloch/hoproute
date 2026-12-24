"""OpenAI-SDK LLM client configured for OpenRouter with routing, reasoning telemetry, and caching.

Prevents the `OPENAI_API_KEY` silent fallback trap, supports OpenRouter `GET /api/v1/models`
capability discovery, unified `reasoning` controls (`none`/`minimal`/`low`/etc.),
`reasoning_tokens` + `finish_reason` telemetry, L2 edge caching, and L1 SQLite caching.

Key entry points: `LLMClient`, `LLMRequestConfig`, `LLMResult`, `PromptCache`,
`fetch_openrouter_models()`.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar, cast

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel

TModel = TypeVar("TModel", bound=BaseModel)

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def normalize_openrouter_model(
    model_name: str, api_base: str = "https://openrouter.ai/api/v1"
) -> str:
    """Normalize model slugs for OpenRouter's OpenAI-compatible API (strips `openrouter/`)."""
    cleaned = model_name.strip()
    if "openrouter.ai" in api_base and cleaned.startswith("openrouter/"):
        return cleaned.removeprefix("openrouter/")
    return cleaned


def strip_json_fences(raw: str) -> str:
    cleaned = _JSON_FENCE_RE.sub("", raw.strip()).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def fetch_openrouter_models(
    api_base: str = "https://openrouter.ai/api/v1",
    api_key: str | None = None,
    timeout_s: float = 15.0,
) -> dict[str, dict[str, Any]]:
    """Query OpenRouter `GET /api/v1/models` for live pricing and `reasoning` capabilities."""
    url = f"{api_base.rstrip('/')}/models"
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return {str(m["id"]): m for m in (payload.get("data") or []) if "id" in m}


def _extract_reasoning_text(message: Any) -> str:
    if message is None:
        return ""
    extra = getattr(message, "model_extra", None) or {}
    direct = (
        getattr(message, "reasoning", None)
        or extra.get("reasoning")
        or extra.get("reasoning_content")
    )
    if isinstance(direct, str) and direct.strip():
        return direct.strip()

    details = getattr(message, "reasoning_details", None) or extra.get("reasoning_details")
    if isinstance(details, list):
        parts: list[str] = []
        for item in details:
            if not isinstance(item, dict):
                continue
            txt = item.get("text") or item.get("summary")
            if isinstance(txt, str) and txt.strip():
                parts.append(txt.strip())
        return "\n".join(parts)
    return ""


def _extract_reasoning_tokens(usage: Any) -> int:
    if usage is None:
        return 0
    details = getattr(usage, "completion_tokens_details", None)
    if details is None:
        extra = getattr(usage, "model_extra", None) or {}
        details = extra.get("completion_tokens_details")
    if isinstance(details, dict):
        return int(details.get("reasoning_tokens") or 0)
    return int(getattr(details, "reasoning_tokens", 0) or 0)


@dataclass(frozen=True, slots=True)
class LLMRequestConfig:
    """Configurable defaults for OpenRouter / OpenAI-compatible inference."""

    reasoning_effort: str = "none"
    reasoning_exclude: bool = False
    provider_sort: str = "latency"
    require_parameters: bool = True
    zdr: bool = False
    openrouter_cache: bool = True
    openrouter_cache_ttl: int = 3600
    app_title: str = "HopRoute"
    hide_from_rankings: bool = True


@dataclass(frozen=True, slots=True)
class LLMResult:
    text: str
    model: str
    cached: bool
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    finish_reason: str = ""
    reasoning_text: str = ""

    @property
    def visible_output_tokens(self) -> int:
        return max(0, self.completion_tokens - self.reasoning_tokens)


class PromptCache:
    """Thread-safe L1 SQLite prompt-hash cache for reproducible, zero-cost reruns."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path, timeout=30.0) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prompt_cache (
                    cache_key TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    reasoning_tokens INTEGER NOT NULL DEFAULT 0,
                    cost_usd REAL NOT NULL DEFAULT 0.0,
                    finish_reason TEXT NOT NULL DEFAULT '',
                    reasoning_text TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL
                )
                """
            )
            cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(prompt_cache)").fetchall()}
            migrations = {
                "cost_usd": "REAL NOT NULL DEFAULT 0.0",
                "reasoning_tokens": "INTEGER NOT NULL DEFAULT 0",
                "finish_reason": "TEXT NOT NULL DEFAULT ''",
                "reasoning_text": "TEXT NOT NULL DEFAULT ''",
            }
            for col_name, col_def in migrations.items():
                if col_name not in cols:
                    conn.execute(f"ALTER TABLE prompt_cache ADD COLUMN {col_name} {col_def}")
            conn.commit()

    @staticmethod
    def make_key(
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        json_mode: bool,
        reasoning_effort: str = "",
    ) -> str:
        payload = json.dumps(
            {
                "model": model,
                "messages": messages,
                "temperature": round(temperature, 4),
                "json_mode": json_mode,
                "reasoning_effort": reasoning_effort,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> LLMResult | None:
        with sqlite3.connect(self.db_path, timeout=30.0) as conn:
            row = conn.execute(
                "SELECT response_text, model, prompt_tokens, completion_tokens, "
                "reasoning_tokens, cost_usd, finish_reason, reasoning_text "
                "FROM prompt_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return None
        return LLMResult(
            text=str(row[0]),
            model=str(row[1]),
            cached=True,
            prompt_tokens=int(row[2]),
            completion_tokens=int(row[3]),
            reasoning_tokens=int(row[4] or 0),
            cost_usd=float(row[5] or 0.0),
            finish_reason=str(row[6] or ""),
            reasoning_text=str(row[7] or ""),
        )

    def put(self, key: str, result: LLMResult) -> None:
        with sqlite3.connect(self.db_path, timeout=30.0) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO prompt_cache
                    (cache_key, model, response_text, prompt_tokens,
                     completion_tokens, reasoning_tokens, cost_usd,
                     finish_reason, reasoning_text, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key,
                    result.model,
                    result.text,
                    result.prompt_tokens,
                    result.completion_tokens,
                    result.reasoning_tokens,
                    result.cost_usd,
                    result.finish_reason,
                    result.reasoning_text,
                    time.time(),
                ),
            )
            conn.commit()


class LLMClient:
    """OpenAI-SDK client tailored for OpenRouter with fallback, caching, and reasoning telemetry."""

    def __init__(
        self,
        model: str,
        fallback_models: list[str] | None = None,
        api_key: str | None = None,
        api_base: str = "https://openrouter.ai/api/v1",
        cache_path: Path | None = None,
        timeout_s: float = 60.0,
        min_interval_s: float = 0.0,
        config: LLMRequestConfig | None = None,
        client: OpenAI | None = None,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.is_openrouter = "openrouter.ai" in self.api_base
        self.config = config or LLMRequestConfig()

        self.models = [normalize_openrouter_model(model, self.api_base)]
        for fb in fallback_models or []:
            norm = normalize_openrouter_model(fb, self.api_base)
            if norm and norm not in self.models:
                self.models.append(norm)

        self.min_interval_s = min_interval_s
        self._last_call_ts = 0.0
        self.timeout_s = timeout_s
        self.cache = PromptCache(cache_path) if cache_path else None

        if client is not None:
            self._client = client
        else:
            cleaned_key = (api_key or "").strip()
            if not cleaned_key:
                if "localhost" in self.api_base or "127.0.0.1" in self.api_base:
                    cleaned_key = "local-dev"
                else:
                    raise ValueError(
                        f"API key is missing or empty for base_url={self.api_base}. "
                        "Set OPENROUTER_API_KEY before creating LLMClient."
                    )

            default_headers: dict[str, str] = {}
            if self.is_openrouter:
                default_headers["X-OpenRouter-Title"] = self.config.app_title
                if self.config.hide_from_rankings:
                    default_headers["X-OpenRouter-App-Visibility"] = "hidden"

            self._client = OpenAI(
                base_url=self.api_base,
                api_key=cleaned_key,
                timeout=timeout_s,
                default_headers=default_headers or None,
            )

    def _build_extra_body(
        self,
        require_params: bool,
        reasoning_effort: str,
    ) -> dict[str, Any] | None:
        if not self.is_openrouter:
            return None
        body: dict[str, Any] = {}
        provider_cfg: dict[str, Any] = {}
        if self.config.provider_sort:
            provider_cfg["sort"] = self.config.provider_sort
        if require_params:
            provider_cfg["require_parameters"] = True
        if self.config.zdr:
            provider_cfg["zdr"] = True
        if provider_cfg:
            body["provider"] = provider_cfg

        eff = reasoning_effort.strip().lower()
        if eff in ("off", "disabled"):
            eff = "none"

        reasoning_cfg: dict[str, Any] = {}
        if eff == "none":
            reasoning_cfg["effort"] = "none"
        elif eff:
            reasoning_cfg["effort"] = eff
            if self.config.reasoning_exclude:
                reasoning_cfg["exclude"] = True
        if reasoning_cfg:
            body["reasoning"] = reasoning_cfg
        return body or None

    def _build_extra_headers(self) -> dict[str, str] | None:
        if not self.is_openrouter or not self.config.openrouter_cache or self.config.zdr:
            return None
        return {
            "X-OpenRouter-Cache": "true",
            "X-OpenRouter-Cache-TTL": str(self.config.openrouter_cache_ttl),
        }

    def complete(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 4096,
        json_mode: bool = False,
        reasoning_effort: str | None = None,
        strict_json: bool = True,
        use_cache: bool = True,
    ) -> LLMResult:
        eff = self.config.reasoning_effort if reasoning_effort is None else reasoning_effort
        if eff.strip().lower() in ("off", "disabled"):
            eff = "none"

        if use_cache and self.cache is not None:
            for candidate_model in self.models:
                key = self.cache.make_key(candidate_model, messages, temperature, json_mode, eff)
                cached = self.cache.get(key)
                if cached is not None:
                    return cached

        typed_messages = cast(list[ChatCompletionMessageParam], messages)
        extra_headers = self._build_extra_headers()
        errors: list[str] = []

        for idx, candidate_model in enumerate(self.models):
            if self.min_interval_s > 0.0 and self._last_call_ts > 0.0:
                elapsed = time.monotonic() - self._last_call_ts
                if elapsed < self.min_interval_s:
                    time.sleep(self.min_interval_s - elapsed)

            current_eff = eff
            # Attempt (json_mode, current_eff), relaxing json_mode or mandatory reasoning on 400/404
            attempts = (
                [(True, current_eff), (False, current_eff)] if json_mode else [(False, current_eff)]
            )
            attempt_idx = 0
            while attempt_idx < len(attempts):
                try_json_mode, try_eff = attempts[attempt_idx]
                attempt_idx += 1

                req_kwargs: dict[str, Any] = {
                    "model": candidate_model,
                    "messages": typed_messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                if try_json_mode:
                    req_kwargs["response_format"] = {"type": "json_object"}
                extra_body = self._build_extra_body(
                    require_params=try_json_mode and self.config.require_parameters,
                    reasoning_effort=try_eff,
                )
                if extra_body is not None:
                    req_kwargs["extra_body"] = extra_body
                if extra_headers is not None:
                    req_kwargs["extra_headers"] = extra_headers

                try:
                    self._last_call_ts = time.monotonic()
                    resp = self._client.chat.completions.create(**req_kwargs)
                    choices = getattr(resp, "choices", None) or []
                    choice0 = choices[0] if choices else None
                    finish_reason = str(getattr(choice0, "finish_reason", "") or "")
                    message = getattr(choice0, "message", None)
                    content = str(getattr(message, "content", "") or "").strip()
                    reasoning_text = _extract_reasoning_text(message)

                    usage = getattr(resp, "usage", None)
                    usage_extra = getattr(usage, "model_extra", None) or {}
                    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
                    reasoning_tokens = _extract_reasoning_tokens(usage)
                    cost_usd = float(usage_extra.get("cost") or 0.0)

                    if not content:
                        raise RuntimeError(
                            f"Empty content (finish_reason={finish_reason}, "
                            f"max_tokens={max_tokens}, reasoning_tokens={reasoning_tokens})"
                        )
                    if json_mode and strict_json:
                        json.loads(strip_json_fences(content))

                    result = LLMResult(
                        text=content,
                        model=str(getattr(resp, "model", None) or candidate_model),
                        cached=False,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        reasoning_tokens=reasoning_tokens,
                        cost_usd=cost_usd,
                        finish_reason=finish_reason,
                        reasoning_text=reasoning_text,
                    )
                    if use_cache and self.cache is not None:
                        key = self.cache.make_key(
                            candidate_model, messages, temperature, json_mode, eff
                        )
                        self.cache.put(key, result)
                    return result

                except Exception as exc:
                    err_low = str(exc).lower()
                    if "reasoning" in err_low and try_eff in ("none", "minimal"):
                        # Mandatory-reasoning model rejected current effort:
                        # step none -> minimal -> low
                        next_eff = "minimal" if try_eff == "none" else "low"
                        upgraded = [
                            (jm, next_eff if e == try_eff else e)
                            for jm, e in attempts[attempt_idx:]
                        ]
                        next_pair = (try_json_mode, next_eff)
                        if next_pair not in upgraded:
                            upgraded.insert(0, next_pair)
                        attempts = attempts[:attempt_idx] + list(dict.fromkeys(upgraded))
                        continue
                    if try_json_mode and (
                        "response_format" in err_low
                        or "require_parameters" in err_low
                        or "400" in err_low
                        or "404" in err_low
                    ):
                        continue
                    errors.append(f"{candidate_model}: {exc}")
                    break

            if idx < len(self.models) - 1:
                time.sleep(0.5)

        raise RuntimeError("All LLM models failed:\n" + "\n".join(errors))

    def complete_json_model(
        self,
        messages: list[dict[str, str]],
        schema: type[TModel],
        temperature: float = 0.0,
        max_tokens: int = 4096,
        reasoning_effort: str | None = None,
    ) -> tuple[TModel, LLMResult]:
        res = self.complete(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
            reasoning_effort=reasoning_effort,
        )
        cleaned = strip_json_fences(res.text)
        parsed = schema.model_validate_json(cleaned)
        return parsed, res
