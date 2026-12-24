# src/hoproute/observability/tracer.py
"""OpenTelemetry and OpenInference tracing integration for Arize Phoenix.

Emits hierarchical span trees (Routing -> Retrieval -> Reranking -> Synthesis -> Verification)
correlated with MLflow runs and artifact versions.

Key entry points: `init_tracer()`, `trace_span()`, `HopRouteTracer`.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor


class HopRouteTracer:
    """Manages OpenTelemetry tracer lifecycle and Phoenix OTLP HTTP span export."""

    def __init__(
        self, endpoint: str = "http://localhost:6006/v1/traces", project_name: str = "hoproute"
    ) -> None:
        self.endpoint = endpoint
        self.project_name = project_name
        self._provider: TracerProvider | None = None
        self._tracer: trace.Tracer | None = None

    def initialize(self) -> trace.Tracer:
        if self._tracer is not None:
            return self._tracer

        resource = Resource.create(
            {"service.name": self.project_name, "project.name": self.project_name}
        )
        provider = TracerProvider(resource=resource)
        exporter = OTLPSpanExporter(endpoint=self.endpoint)
        processor = BatchSpanProcessor(exporter)
        provider.add_span_processor(processor)
        trace.set_tracer_provider(provider)

        self._provider = provider
        self._tracer = trace.get_tracer("hoproute", "0.1.0")
        return self._tracer

    @contextlib.contextmanager
    def span(self, name: str, attributes: dict[str, Any] | None = None) -> Iterator[trace.Span]:
        tracer = self.initialize()
        with tracer.start_as_current_span(name) as sp:
            if attributes:
                for k, v in attributes.items():
                    if v is not None:
                        sp.set_attribute(k, v)
            yield sp


_GLOBAL_TRACER: HopRouteTracer | None = None


def get_tracer(
    endpoint: str = "http://localhost:6006/v1/traces", project: str = "hoproute"
) -> HopRouteTracer:
    global _GLOBAL_TRACER
    if _GLOBAL_TRACER is None:
        _GLOBAL_TRACER = HopRouteTracer(endpoint=endpoint, project_name=project)
        _GLOBAL_TRACER.initialize()
    return _GLOBAL_TRACER
