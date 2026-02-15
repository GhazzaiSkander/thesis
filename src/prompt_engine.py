"""Loads and renders Jinja2 prompt templates from the prompts/ directory."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from jinja2 import Environment, FileSystemLoader


class PromptEngine:
    """Loads prompt templates from disk and renders them with provided variables.

    Templates use Jinja2 syntax and live in the prompts/ directory for easy
    editing by researchers without touching Python code.
    """

    def __init__(self, prompts_dir: str = "prompts/", config: Optional[Dict[str, Any]] = None):
        """Initialize the prompt engine.

        Args:
            prompts_dir: Path to the directory containing prompt templates.
            config: Optional config dict with prompt file name overrides.
        """
        self._prompts_dir = Path(prompts_dir)
        if not self._prompts_dir.is_dir():
            raise FileNotFoundError(f"Prompts directory not found: {self._prompts_dir}")

        self._env = Environment(
            loader=FileSystemLoader(str(self._prompts_dir)),
            keep_trailing_newline=True,
        )

        # Allow config to override default template file names
        prompts_cfg = (config or {}).get("prompts", {})
        self._system_file = prompts_cfg.get("system", "system.txt")
        self._batch_file = prompts_cfg.get("batch", "transform_batch.txt")
        self._single_file = prompts_cfg.get("single", "transform_single.txt")

    def get_system_prompt(self) -> str:
        """Load and return the system prompt text."""
        path = self._prompts_dir / self._system_file
        return path.read_text(encoding="utf-8").strip()

    def render_batch(
        self,
        data: List[Any],
        instruction: str,
        examples: Optional[List[Tuple[str, str]]] = None,
        knowledge: Optional[str] = None,
        columns: Optional[List[str]] = None,
    ) -> str:
        """Render the batch transformation prompt.

        Args:
            data: List of items to transform.
            instruction: Natural language transformation instruction.
            examples: Optional few-shot (input, output) example pairs.
            knowledge: Optional additional context string.
            columns: Optional column names for multi-column data.

        Returns:
            Rendered prompt string ready to send to an LLM.
        """
        template = self._env.get_template(self._batch_file)
        return template.render(
            data=data,
            instruction=instruction,
            examples=examples,
            knowledge=knowledge,
            columns=columns,
        )

    def render_single(
        self,
        item: Any,
        instruction: str,
        examples: Optional[List[Tuple[str, str]]] = None,
    ) -> str:
        """Render the single-item transformation prompt.

        Args:
            item: Single input item to transform.
            instruction: Natural language transformation instruction.
            examples: Optional few-shot (input, output) example pairs.

        Returns:
            Rendered prompt string ready to send to an LLM.
        """
        template = self._env.get_template(self._single_file)
        return template.render(
            item=item,
            instruction=instruction,
            examples=examples,
        )
