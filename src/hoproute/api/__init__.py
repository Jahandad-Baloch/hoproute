# src/hoproute/api/__init__.py
"""FastAPI application entry point for the HopRoute serving platform.

Key entry points: `app`.
"""

from hoproute.api.app import app

__all__ = ["app"]
