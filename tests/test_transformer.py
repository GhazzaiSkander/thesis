"""Tests for src.transformer — core transformation logic (unit tests, no API calls)."""

import pytest

from src.transformer import (
    TransformRequest,
    TransformResult,
    _format_data,
    _preprocess_nulls,
    _restore_nulls,
)


class TestPreprocessNulls:
    """Tests for null detection and removal."""

    def test_no_nulls(self):
        data = ["a", "b", "c"]
        mask, clean = _preprocess_nulls(data, {"NULL", "", "N/A"})
        assert mask == [False, False, False]
        assert clean == ["a", "b", "c"]

    def test_with_nulls(self):
        data = ["a", "NULL", "b", "", "c"]
        mask, clean = _preprocess_nulls(data, {"NULL", "", "N/A"})
        assert mask == [False, True, False, True, False]
        assert clean == ["a", "b", "c"]

    def test_all_nulls(self):
        data = ["NULL", "", "N/A"]
        mask, clean = _preprocess_nulls(data, {"NULL", "", "N/A"})
        assert mask == [True, True, True]
        assert clean == []

    def test_multi_column_null(self):
        data = [["a", "b"], ["NULL", ""], ["c", "d"]]
        mask, clean = _preprocess_nulls(data, {"NULL", "", "N/A"})
        assert mask == [False, True, False]
        assert clean == [["a", "b"], ["c", "d"]]

    def test_multi_column_partial_not_null(self):
        """A row with only some null values is NOT considered null."""
        data = [["a", "NULL"], ["NULL", ""]]
        mask, clean = _preprocess_nulls(data, {"NULL", "", "N/A"})
        assert mask == [False, True]
        assert clean == [["a", "NULL"]]


class TestFormatData:
    """Tests for multi-column formatting."""

    def test_no_columns_passthrough(self):
        data = ["a", "b", "c"]
        assert _format_data(data, None) == ["a", "b", "c"]

    def test_with_columns(self):
        data = [["LA", "CA"], ["NYC", "NY"]]
        result = _format_data(data, ["city", "state"])
        assert result == ["city: LA, state: CA", "city: NYC, state: NY"]

    def test_empty_data(self):
        assert _format_data([], ["city"]) == []

    def test_mismatched_columns_passthrough(self):
        """If row length doesn't match column count, pass through unchanged."""
        data = [["a", "b", "c"]]
        result = _format_data(data, ["x", "y"])
        assert result == [["a", "b", "c"]]


class TestRestoreNulls:
    """Tests for null restoration after transformation."""

    def test_basic_restore(self):
        results = ["A", "B"]
        null_mask = [False, True, False]
        original = ["a", "NULL", "b"]
        final = _restore_nulls(results, null_mask, original)
        assert final == ["A", "NULL", "B"]

    def test_no_nulls(self):
        results = ["A", "B", "C"]
        null_mask = [False, False, False]
        original = ["a", "b", "c"]
        final = _restore_nulls(results, null_mask, original)
        assert final == ["A", "B", "C"]

    def test_all_nulls(self):
        results = []
        null_mask = [True, True]
        original = ["NULL", ""]
        final = _restore_nulls(results, null_mask, original)
        assert final == ["NULL", ""]


class TestTransformRequest:
    """Tests for TransformRequest dataclass."""

    def test_minimal_request(self):
        req = TransformRequest(data=["a", "b"], instruction="test")
        assert req.data == ["a", "b"]
        assert req.instruction == "test"
        assert req.columns is None
        assert req.examples is None
        assert req.provider is None

    def test_full_request(self):
        req = TransformRequest(
            data=["a"],
            instruction="test",
            columns=["col1"],
            examples=[("a", "A")],
            knowledge="some context",
            provider="openai",
            model="gpt-4o",
        )
        assert req.provider == "openai"
        assert req.model == "gpt-4o"
        assert req.knowledge == "some context"


class TestTransformResult:
    """Tests for TransformResult dataclass."""

    def test_successful_result(self):
        res = TransformResult(
            success=True,
            data=["A", "B"],
            input_count=2,
            output_count=2,
            chunks_processed=1,
            api_calls=1,
            retries=0,
            processing_time=1.5,
        )
        assert res.success is True
        assert res.error is None
        assert res.experiment_id is None

    def test_failed_result(self):
        res = TransformResult(
            success=False,
            data=[],
            input_count=2,
            output_count=0,
            chunks_processed=0,
            api_calls=1,
            retries=3,
            processing_time=5.0,
            error="Parse failed",
        )
        assert res.success is False
        assert res.error == "Parse failed"
