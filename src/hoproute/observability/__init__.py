# src/hoproute/observability/__init__.py
"""Runtime observability, OpenInference tracing, and Arize Phoenix integration.

Key entry points: `HopRouteTracer`, `get_tracer`.
"""

from hoproute.observability.tracer import HopRouteTracer, get_tracer

__all__ = ["HopRouteTracer", "get_tracer"]
