"""Tests for src.prompt_engine — prompt template loading and rendering."""

import pytest

from src.prompt_engine import PromptEngine


@pytest.fixture
def engine():
    """Create a PromptEngine pointing to the project's prompts/ directory."""
    return PromptEngine(prompts_dir="prompts/")


class TestPromptEngine:
    """Tests for PromptEngine."""

    def test_init_missing_dir_raises(self):
        with pytest.raises(FileNotFoundError):
            PromptEngine(prompts_dir="nonexistent_dir/")

    def test_get_system_prompt(self, engine):
        prompt = engine.get_system_prompt()
        assert "JSON array" in prompt
        assert "EXACTLY the same number" in prompt
        assert len(prompt) > 50

    def test_render_batch_basic(self, engine):
        rendered = engine.render_batch(
            data=["los angeles", "new york"],
            instruction="Standardize city names",
        )
        assert "Standardize city names" in rendered
        assert "los angeles" in rendered
        assert "new york" in rendered
        assert "2 items" in rendered
        assert "exactly 2" in rendered

    def test_render_batch_with_examples(self, engine):
        rendered = engine.render_batch(
            data=["CA"],
            instruction="Standardize states",
            examples=[("California", "CA"), ("new york", "NY")],
        )
        assert "EXAMPLES" in rendered
        assert "California" in rendered
        assert "NY" in rendered

    def test_render_batch_with_knowledge(self, engine):
        rendered = engine.render_batch(
            data=["test"],
            instruction="Transform",
            knowledge="US state codes follow ISO 3166-2",
        )
        assert "CONTEXT" in rendered
        assert "ISO 3166-2" in rendered

    def test_render_batch_with_columns(self, engine):
        rendered = engine.render_batch(
            data=["city: LA, state: CA"],
            instruction="Standardize",
            columns=["city", "state"],
        )
        assert "city, state" in rendered

    def test_render_batch_no_examples_no_examples_section(self, engine):
        rendered = engine.render_batch(
            data=["test"],
            instruction="Do something",
        )
        assert "EXAMPLES" not in rendered

    def test_render_batch_no_knowledge_no_context_section(self, engine):
        rendered = engine.render_batch(
            data=["test"],
            instruction="Do something",
        )
        assert "CONTEXT" not in rendered

    def test_render_single_basic(self, engine):
        rendered = engine.render_single(
            item="los angeles",
            instruction="Standardize city name",
        )
        assert "Standardize city name" in rendered
        assert "los angeles" in rendered

    def test_render_single_with_examples(self, engine):
        rendered = engine.render_single(
            item="CA",
            instruction="Expand state code",
            examples=[("NY", "New York"), ("TX", "Texas")],
        )
        assert "EXAMPLES" in rendered
        assert "New York" in rendered
        assert "Texas" in rendered

    def test_render_single_no_examples(self, engine):
        rendered = engine.render_single(
            item="test",
            instruction="Transform",
        )
        assert "EXAMPLES" not in rendered
