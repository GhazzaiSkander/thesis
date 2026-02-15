"""Split data into LLM-friendly chunks."""

import json
import math
from typing import Any, List

# Approximate context limits (in characters) for chunk size estimation
_CONTEXT_CHAR_LIMITS = {
    "openai": 80_000,
    "anthropic": 150_000,
    "mistral": 80_000,
    "ollama": 80_000,
}

# Reserve this fraction of context for the prompt template + system prompt + response
_OVERHEAD_FRACTION = 0.4


def chunk_data(data: List[Any], max_items: int = 50) -> List[List[Any]]:
    """Split a list into fixed-size chunks.

    Args:
        data: Input list to chunk.
        max_items: Maximum number of items per chunk.

    Returns:
        List of chunks, where each chunk is a list of items.
    """
    if max_items < 1:
        raise ValueError("max_items must be >= 1")

    if not data:
        return []

    return [data[i : i + max_items] for i in range(0, len(data), max_items)]


def estimate_chunk_size(
    data: List[Any],
    instruction: str,
    provider: str = "anthropic",
    min_items: int = 5,
    max_items: int = 50,
) -> int:
    """Estimate optimal chunk size based on data characteristics and context limits.

    Uses a heuristic: compute average item size in characters, estimate how many
    items fit within the provider's context window after reserving space for
    the prompt overhead and the response.

    Args:
        data: Input data to estimate for.
        instruction: The transformation instruction (contributes to overhead).
        provider: LLM provider name for context limit lookup.
        min_items: Minimum allowed chunk size.
        max_items: Maximum allowed chunk size.

    Returns:
        Estimated optimal number of items per chunk.
    """
    if not data:
        return max_items

    # Estimate average item size in characters
    sample = data[:100]  # Sample first 100 items
    total_chars = sum(len(json.dumps(item)) for item in sample)
    avg_item_chars = total_chars / len(sample)

    # Each item appears twice: once in the input, once in the response
    chars_per_item = avg_item_chars * 2

    # Available context (after overhead)
    context_limit = _CONTEXT_CHAR_LIMITS.get(provider, 80_000)
    overhead = len(instruction) * 3 + 2000  # instruction repeated + template text
    available = (context_limit * (1 - _OVERHEAD_FRACTION)) - overhead

    if available <= 0 or chars_per_item <= 0:
        return min_items

    estimated = int(math.floor(available / chars_per_item))
    return max(min_items, min(estimated, max_items))
