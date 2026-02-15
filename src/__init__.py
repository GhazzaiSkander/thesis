"""LLM Data Transformer v2 — LLM-native data transformation framework.

Public API:
    transform()        — Main entry point for transforming data
    TransformRequest   — Input specification for a transformation
    TransformResult    — Output from a transformation
"""

from .transformer import TransformRequest, TransformResult, transform

__all__ = ["transform", "TransformRequest", "TransformResult"]
