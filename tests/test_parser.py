"""Tests for src.parser — LLM response parsing."""

import pytest

from src.parser import ParseError, parse_response, parse_single_response


class TestParseResponse:
    """Tests for parse_response()."""

    def test_clean_json_array(self):
        text = '["Los Angeles", "San Francisco", "New York"]'
        result = parse_response(text, expected_count=3)
        assert result == ["Los Angeles", "San Francisco", "New York"]

    def test_json_array_with_numbers(self):
        text = "[1, 2, 3, 4]"
        result = parse_response(text, expected_count=4)
        assert result == [1, 2, 3, 4]

    def test_json_array_with_mixed_types(self):
        text = '["hello", 42, null, true]'
        result = parse_response(text, expected_count=4)
        assert result == ["hello", 42, None, True]

    def test_markdown_code_block(self):
        text = '```json\n["CA", "NY", "TX"]\n```'
        result = parse_response(text, expected_count=3)
        assert result == ["CA", "NY", "TX"]

    def test_markdown_code_block_no_language(self):
        text = '```\n["CA", "NY", "TX"]\n```'
        result = parse_response(text, expected_count=3)
        assert result == ["CA", "NY", "TX"]

    def test_json_with_prefix_text(self):
        text = 'Here is the result:\n["CA", "NY", "TX"]'
        result = parse_response(text, expected_count=3)
        assert result == ["CA", "NY", "TX"]

    def test_json_with_suffix_text(self):
        text = '["CA", "NY", "TX"]\nI hope this helps!'
        result = parse_response(text, expected_count=3)
        assert result == ["CA", "NY", "TX"]

    def test_json_with_surrounding_text(self):
        text = 'The transformed values are:\n["CA", "NY", "TX"]\nLet me know if you need changes.'
        result = parse_response(text, expected_count=3)
        assert result == ["CA", "NY", "TX"]

    def test_line_based_fallback(self):
        text = '"Los Angeles"\n"San Francisco"\n"New York"'
        result = parse_response(text, expected_count=3)
        assert result == ["Los Angeles", "San Francisco", "New York"]

    def test_line_based_with_numbering(self):
        text = '1. "CA"\n2. "NY"\n3. "TX"'
        result = parse_response(text, expected_count=3)
        assert result == ["CA", "NY", "TX"]

    def test_count_mismatch_raises(self):
        text = '["CA", "NY"]'
        with pytest.raises(ParseError, match="Expected 3 items but parsed 2"):
            parse_response(text, expected_count=3)

    def test_unparseable_raises(self):
        text = "This is not JSON at all and has no structure."
        with pytest.raises(ParseError):
            parse_response(text, expected_count=3)

    def test_empty_array(self):
        text = "[]"
        result = parse_response(text, expected_count=0)
        assert result == []

    def test_nested_json_array(self):
        text = '[["a", "b"], ["c", "d"]]'
        result = parse_response(text, expected_count=2)
        assert result == [["a", "b"], ["c", "d"]]

    def test_whitespace_around_json(self):
        text = '  \n  ["CA", "NY", "TX"]  \n  '
        result = parse_response(text, expected_count=3)
        assert result == ["CA", "NY", "TX"]

    def test_unicode_values(self):
        text = '["München", "São Paulo", "東京"]'
        result = parse_response(text, expected_count=3)
        assert result == ["München", "São Paulo", "東京"]


class TestParseSingleResponse:
    """Tests for parse_single_response()."""

    def test_json_string(self):
        assert parse_single_response('"California"') == "California"

    def test_json_number(self):
        assert parse_single_response("42") == 42

    def test_plain_text(self):
        assert parse_single_response("California") == "California"

    def test_quoted_plain_text(self):
        assert parse_single_response('"California"') == "California"

    def test_code_block(self):
        assert parse_single_response('```json\n"CA"\n```') == "CA"

    def test_single_quoted(self):
        assert parse_single_response("'California'") == "California"

    def test_whitespace_stripping(self):
        assert parse_single_response("  California  ") == "California"
