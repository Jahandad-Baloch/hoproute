"""OpenTelemetry and OpenInference tracing integration for Arize Phoenix.

Registers an OTLP HTTP tracer provider bound to the target Phoenix project (`hoproute`)
and emits hierarchical OpenInference spans (`CHAIN` -> `RETRIEVER` -> `LLM`)
correlated with MLflow runs and model versions.

Key entry points: `HopRouteTracer`, `get_tracer()`.
"""

from __future__ import annotations

import contextlib
from collections.abc import Generator
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import StatusCode
from phoenix.otel import register


class HopRouteTracer:
    """Manages OpenInference tracer lifecycle and Phoenix OTLP HTTP span export."""

    def __init__(
        self,
        endpoint: str = "http://localhost:6006/v1/traces",
        project_name: str = "hoproute",
    ) -> None:
        self.endpoint = endpoint
        self.project_name = project_name
        self._tracer: trace.Tracer | None = None

    def initialize(self) -> trace.Tracer:
        if self._tracer is not None:
            return self._tracer

        register(
            project_name=self.project_name,
            endpoint=self.endpoint,
            protocol="http/protobuf",
            batch=True,
            set_global_tracer_provider=True,
        )
        tracer = trace.get_tracer("hoproute", "0.1.0")
        self._tracer = tracer
        return tracer

    @contextlib.contextmanager
    def span(
        self,
        name: str,
        attributes: dict[str, Any] | None = None,
        span_kind: str | None = None,
    ) -> Generator[trace.Span]:
        tracer = self.initialize()
        with tracer.start_as_current_span(name) as sp:
            if span_kind:
                sp.set_attribute("openinference.span.kind", span_kind)
            if attributes:
                for k, v in attributes.items():
                    if v is not None:
                        sp.set_attribute(k, v)
            yield sp
            sp.set_status(StatusCode.OK)


_GLOBAL_TRACER: HopRouteTracer | None = None


def get_tracer(
    endpoint: str = "http://localhost:6006/v1/traces",
    project: str = "hoproute",
) -> HopRouteTracer:
    global _GLOBAL_TRACER
    if _GLOBAL_TRACER is None:
        _GLOBAL_TRACER = HopRouteTracer(endpoint=endpoint, project_name=project)
        _GLOBAL_TRACER.initialize()
    return _GLOBAL_TRACER
