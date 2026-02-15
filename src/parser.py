"""Parse LLM responses into Python lists. Robust against common LLM quirks."""

import json
import re
from typing import Any, List


class ParseError(Exception):
    """Raised when an LLM response cannot be parsed into a valid list."""


def parse_response(text: str, expected_count: int) -> List[Any]:
    """Parse an LLM text response into a Python list.

    Tries multiple strategies in order of reliability:
    1. Direct JSON parse (clean JSON array)
    2. Extract JSON from markdown code block
    3. Strip prefix/suffix text, then JSON parse
    4. Line-based fallback (one item per line)

    Args:
        text: Raw text response from the LLM.
        expected_count: Expected number of items in the result.

    Returns:
        Parsed list of transformed values.

    Raises:
        ParseError: If all parsing strategies fail or count doesn't match.
    """
    text = text.strip()

    # Strategy 1: Direct JSON parse
    result = _try_direct_json(text)
    if result is not None:
        return _validate_count(result, expected_count)

    # Strategy 2: Extract from markdown code block
    result = _try_code_block(text)
    if result is not None:
        return _validate_count(result, expected_count)

    # Strategy 3: Strip prefix/suffix and parse
    result = _try_strip_and_parse(text)
    if result is not None:
        return _validate_count(result, expected_count)

    # Strategy 4: Line-based fallback
    result = _try_line_based(text)
    if result is not None:
        return _validate_count(result, expected_count)

    raise ParseError(
        f"Could not parse LLM response into a JSON array. "
        f"Response starts with: {text[:200]!r}"
    )


def _try_direct_json(text: str) -> list | None:
    """Attempt to parse the full response as a JSON array."""
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return parsed
    except (json.JSONDecodeError, ValueError):
        pass
    return None


def _try_code_block(text: str) -> list | None:
    """Extract JSON from markdown code blocks (```json ... ``` or ``` ... ```)."""
    # Match ```json\n...\n``` or ```\n...\n```
    pattern = r"```(?:json)?\s*\n?(.*?)\n?\s*```"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return _try_direct_json(match.group(1).strip())
    return None


def _try_strip_and_parse(text: str) -> list | None:
    """Find the first '[' and last ']' and try to parse what's between them."""
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        return _try_direct_json(candidate)
    return None


def _try_line_based(text: str) -> list | None:
    """Fall back to treating each non-empty line as a separate value."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    # Remove lines that look like markdown or commentary
    lines = [
        line
        for line in lines
        if not line.startswith(("```", "#", "//", "Here", "Note", "The "))
    ]

    if not lines:
        return None

    result = []
    for line in lines:
        # Strip leading list markers like "1. " or "- "
        cleaned = re.sub(r"^\d+[\.\)]\s*", "", line)
        cleaned = re.sub(r"^[-*]\s*", "", cleaned)

        # Try to parse as JSON value (handles quoted strings, numbers, etc.)
        try:
            result.append(json.loads(cleaned))
        except (json.JSONDecodeError, ValueError):
            # Strip surrounding quotes if present
            if (cleaned.startswith('"') and cleaned.endswith('"')) or (
                cleaned.startswith("'") and cleaned.endswith("'")
            ):
                cleaned = cleaned[1:-1]
            result.append(cleaned)

    return result if result else None


def _validate_count(result: list, expected_count: int) -> list:
    """Validate that the parsed result has the expected number of items.

    Raises:
        ParseError: If the count doesn't match.
    """
    if len(result) != expected_count:
        raise ParseError(
            f"Expected {expected_count} items but parsed {len(result)}. "
            f"First 3 items: {result[:3]!r}"
        )
    return result


def parse_single_response(text: str) -> Any:
    """Parse a single-item LLM response.

    Args:
        text: Raw text response for a single transformation.

    Returns:
        The parsed single value.
    """
    text = text.strip()

    # Try JSON parse first
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        pass

    # Strip markdown code blocks
    pattern = r"```(?:json)?\s*\n?(.*?)\n?\s*```"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        inner = match.group(1).strip()
        try:
            return json.loads(inner)
        except (json.JSONDecodeError, ValueError):
            return inner

    # Strip surrounding quotes
    if (text.startswith('"') and text.endswith('"')) or (
        text.startswith("'") and text.endswith("'")
    ):
        return text[1:-1]

    return text
