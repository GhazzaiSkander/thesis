"""Main transformation engine. Single entry point: transform()"""

import argparse
import json
import logging
import os
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import yaml

from .chunker import chunk_data, estimate_chunk_size
from .llm_client import LLMClient, LLMResponse
from .parser import ParseError, parse_response, parse_single_response
from .prompt_engine import PromptEngine

logger = logging.getLogger(__name__)


@dataclass
class TransformRequest:
    """Request object for a data transformation."""

    data: List[Any]
    """Input data: flat list of values, or list of lists for multi-column."""

    instruction: str
    """Natural language transformation instruction."""

    columns: Optional[List[str]] = None
    """Column names for multi-column data."""

    examples: Optional[List[Tuple[str, str]]] = None
    """Few-shot (input, output) example pairs."""

    knowledge: Optional[str] = None
    """Additional context to include in the prompt."""

    provider: Optional[str] = None
    """Override the default provider from config."""

    model: Optional[str] = None
    """Override the default model from config."""


@dataclass
class TransformResult:
    """Result of a data transformation."""

    success: bool
    data: List[Any]
    """Transformed data (always a list with len == input count)."""

    input_count: int
    output_count: int
    chunks_processed: int
    api_calls: int
    retries: int
    processing_time: float
    error: Optional[str] = None
    experiment_id: Optional[str] = None
    """Reference to saved experiment JSON file."""

    token_usage: Dict[str, int] = field(default_factory=lambda: {"input": 0, "output": 0})


def transform(request: TransformRequest, config_path: str = "config.yaml") -> TransformResult:
    """Transform data using an LLM according to a natural language instruction.

    Algorithm:
    1. Load config
    2. Preprocess data (handle nulls, format multi-column rows)
    3. Chunk data based on config
    4. For each chunk:
       a. Render prompt template with chunk data
       b. Send to LLM via llm_client
       c. Parse JSON response
       d. Validate count matches chunk size
       e. Retry if validation fails
    5. Merge all chunk results
    6. Restore null positions
    7. Final validation: len(input) == len(output)
    8. Save experiment
    9. Return result

    Args:
        request: TransformRequest with data and instruction.
        config_path: Path to config.yaml.

    Returns:
        TransformResult with transformed data and metadata.
    """
    start_time = time.time()
    config = _load_config(config_path)

    # Determine provider
    provider = request.provider or config.get("default_provider", "anthropic")
    model = request.model  # May be None — LLMClient will use config default

    # Initialize components
    prompts_dir = config.get("prompts", {}).get("directory", "prompts/")
    prompt_engine = PromptEngine(prompts_dir=prompts_dir, config=config)
    llm_client = LLMClient(provider=provider, model=model, _config=config)

    system_prompt = prompt_engine.get_system_prompt()

    # Preprocess: identify null positions
    validation_cfg = config.get("validation", {})
    null_markers = set(validation_cfg.get("null_markers", ["NULL", "None", "N/A", ""]))
    preserve_nulls = validation_cfg.get("preserve_nulls", True)

    null_mask, clean_data = _preprocess_nulls(request.data, null_markers)

    # Format multi-column rows as strings for the prompt
    formatted_data = _format_data(clean_data, request.columns)

    # Determine processing mode
    processing_cfg = config.get("processing", {})
    mode = processing_cfg.get("mode", "batch")
    max_retries = processing_cfg.get("max_retries", 3)

    # Chunking
    chunking_cfg = config.get("chunking", {})
    max_items = chunking_cfg.get("max_items_per_chunk", 50)

    if chunking_cfg.get("auto_size", False) and mode == "batch":
        max_items = estimate_chunk_size(
            formatted_data,
            request.instruction,
            provider=provider,
            min_items=chunking_cfg.get("min_items_per_chunk", 5),
            max_items=max_items,
        )

    # Process
    all_results: List[Any] = []
    total_api_calls = 0
    total_retries = 0
    total_input_tokens = 0
    total_output_tokens = 0
    prompts_sent: List[str] = []
    raw_responses: List[str] = []

    if mode == "single":
        # Single-item mode
        for item in formatted_data:
            user_prompt = prompt_engine.render_single(
                item=item,
                instruction=request.instruction,
                examples=request.examples,
            )
            prompts_sent.append(user_prompt)

            result_value, calls, retries, response = _call_with_retries_single(
                llm_client, system_prompt, user_prompt, max_retries
            )
            all_results.append(result_value)
            total_api_calls += calls
            total_retries += retries
            if response:
                total_input_tokens += response.input_tokens
                total_output_tokens += response.output_tokens
                raw_responses.append(response.text)
    else:
        # Batch mode
        chunks = chunk_data(formatted_data, max_items=max_items)

        for chunk_idx, chunk in enumerate(chunks):
            user_prompt = prompt_engine.render_batch(
                data=chunk,
                instruction=request.instruction,
                examples=request.examples,
                knowledge=request.knowledge,
                columns=request.columns,
            )
            prompts_sent.append(user_prompt)

            chunk_results, calls, retries, response = _call_with_retries_batch(
                llm_client, system_prompt, user_prompt, len(chunk), max_retries
            )
            all_results.extend(chunk_results)
            total_api_calls += calls
            total_retries += retries
            if response:
                total_input_tokens += response.input_tokens
                total_output_tokens += response.output_tokens
                raw_responses.append(response.text)

            logger.info(
                "Chunk %d/%d processed: %d items",
                chunk_idx + 1,
                len(chunks),
                len(chunk_results),
            )

    # Restore nulls
    if preserve_nulls:
        final_data = _restore_nulls(all_results, null_mask, request.data)
    else:
        final_data = _restore_nulls(all_results, null_mask, request.data)

    # Final validation
    processing_time = time.time() - start_time
    error = None
    success = True

    if len(final_data) != len(request.data):
        error = (
            f"Output count mismatch: expected {len(request.data)}, "
            f"got {len(final_data)}"
        )
        success = False
        logger.error(error)

    # Save experiment
    experiment_id = None
    exp_cfg = config.get("experiments", {})
    if exp_cfg.get("enabled", True):
        experiment_id = _save_experiment(
            config=config,
            request=request,
            final_data=final_data,
            provider=provider,
            model=llm_client.model or "",
            processing_time=processing_time,
            api_calls=total_api_calls,
            retries=total_retries,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            prompts_sent=prompts_sent if exp_cfg.get("save_prompts", True) else [],
            raw_responses=raw_responses,
            success=success,
            error=error,
        )

    return TransformResult(
        success=success,
        data=final_data,
        input_count=len(request.data),
        output_count=len(final_data),
        chunks_processed=len(chunk_data(formatted_data, max_items=max_items)) if mode == "batch" else len(formatted_data),
        api_calls=total_api_calls,
        retries=total_retries,
        processing_time=processing_time,
        error=error,
        experiment_id=experiment_id,
        token_usage={"input": total_input_tokens, "output": total_output_tokens},
    )


def _preprocess_nulls(
    data: List[Any], null_markers: set
) -> Tuple[List[bool], List[Any]]:
    """Identify and remove null values from data.

    Returns:
        (null_mask, clean_data) where null_mask[i] is True if data[i] was null.
    """
    null_mask = []
    clean_data = []

    for item in data:
        if isinstance(item, list):
            # Multi-column: check if ALL values are null
            is_null = all(str(v).strip() in null_markers for v in item)
        else:
            is_null = str(item).strip() in null_markers

        null_mask.append(is_null)
        if not is_null:
            clean_data.append(item)

    return null_mask, clean_data


def _format_data(data: List[Any], columns: Optional[List[str]]) -> List[Any]:
    """Format multi-column rows as readable strings for the prompt."""
    if not columns or not data:
        return data

    formatted = []
    for row in data:
        if isinstance(row, (list, tuple)) and len(row) == len(columns):
            parts = [f"{col}: {val}" for col, val in zip(columns, row)]
            formatted.append(", ".join(parts))
        else:
            formatted.append(row)

    return formatted


def _restore_nulls(
    results: List[Any], null_mask: List[bool], original_data: List[Any]
) -> List[Any]:
    """Re-insert null values at their original positions."""
    final = []
    result_idx = 0

    for i, is_null in enumerate(null_mask):
        if is_null:
            final.append(original_data[i])
        else:
            if result_idx < len(results):
                final.append(results[result_idx])
                result_idx += 1
            else:
                final.append(original_data[i])

    return final


def _call_with_retries_batch(
    client: LLMClient,
    system_prompt: str,
    user_prompt: str,
    expected_count: int,
    max_retries: int,
) -> Tuple[List[Any], int, int, Optional[LLMResponse]]:
    """Call LLM and parse batch response, retrying on parse failures.

    Returns:
        (results, api_calls, retries, last_response)
    """
    api_calls = 0
    retries = 0
    last_response = None

    for attempt in range(max_retries + 1):
        response = client.complete(system_prompt, user_prompt)
        api_calls += 1
        last_response = response

        try:
            results = parse_response(response.text, expected_count)
            return results, api_calls, retries, last_response
        except ParseError as e:
            logger.warning(
                "Parse failed (attempt %d/%d): %s",
                attempt + 1,
                max_retries + 1,
                str(e),
            )
            if attempt < max_retries:
                retries += 1

    # All retries exhausted — return what we have or raise
    raise RuntimeError(
        f"Failed to parse LLM response after {max_retries + 1} attempts. "
        f"Last response: {last_response.text[:300] if last_response else 'None'}"
    )


def _call_with_retries_single(
    client: LLMClient,
    system_prompt: str,
    user_prompt: str,
    max_retries: int,
) -> Tuple[Any, int, int, Optional[LLMResponse]]:
    """Call LLM for a single item, with retries.

    Returns:
        (result_value, api_calls, retries, last_response)
    """
    api_calls = 0
    retries = 0
    last_response = None

    for attempt in range(max_retries + 1):
        response = client.complete(system_prompt, user_prompt)
        api_calls += 1
        last_response = response

        try:
            value = parse_single_response(response.text)
            return value, api_calls, retries, last_response
        except Exception as e:
            logger.warning(
                "Single parse failed (attempt %d/%d): %s",
                attempt + 1,
                max_retries + 1,
                str(e),
            )
            if attempt < max_retries:
                retries += 1

    # Return raw text as fallback
    return last_response.text if last_response else "", api_calls, retries, last_response


def _save_experiment(
    config: Dict,
    request: TransformRequest,
    final_data: List[Any],
    provider: str,
    model: str,
    processing_time: float,
    api_calls: int,
    retries: int,
    input_tokens: int,
    output_tokens: int,
    prompts_sent: List[str],
    raw_responses: List[str],
    success: bool,
    error: Optional[str],
) -> str:
    """Save experiment results to a JSON file."""
    exp_cfg = config.get("experiments", {})
    output_dir = Path(exp_cfg.get("output_dir", "experiments/"))
    output_dir.mkdir(parents=True, exist_ok=True)

    experiment_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]

    experiment = {
        "id": experiment_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "instruction": request.instruction,
        "provider": provider,
        "model": model,
        "input_count": len(request.data),
        "output_count": len(final_data),
        "processing_time": round(processing_time, 3),
        "api_calls": api_calls,
        "retries": retries,
        "token_usage": {"input": input_tokens, "output": output_tokens},
        "success": success,
        "error": error,
    }

    if prompts_sent:
        experiment["prompts_sent"] = prompts_sent
    if raw_responses:
        experiment["raw_responses"] = raw_responses

    # Include few-shot examples if present
    if request.examples:
        experiment["examples"] = [
            {"input": inp, "output": out} for inp, out in request.examples
        ]

    filepath = output_dir / f"{experiment_id}.json"
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(experiment, f, indent=2, ensure_ascii=False, default=str)

    logger.info("Experiment saved: %s", filepath)
    return experiment_id


def _load_config(config_path: str) -> Dict:
    """Load configuration from YAML."""
    from .llm_client import _find_config

    path = _find_config(config_path)
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    """CLI entry point for the transformer."""
    parser = argparse.ArgumentParser(
        description="LLM Data Transformer — transform CSV data using natural language."
    )
    parser.add_argument("--input", required=True, help="Path to input CSV file")
    parser.add_argument("--instruction", required=True, help="Transformation instruction")
    parser.add_argument("--column", help="Specific column to transform")
    parser.add_argument("--columns", nargs="*", help="Multiple columns to transform")
    parser.add_argument("--provider", help="LLM provider (openai, anthropic, mistral, ollama)")
    parser.add_argument("--model", help="Specific model to use")
    parser.add_argument("--output", default="output.csv", help="Output CSV path")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    parser.add_argument(
        "--examples",
        nargs="*",
        help="Few-shot examples as input:output pairs (e.g., 'California:CA' 'new york:NY')",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # Load input CSV
    df = pd.read_csv(args.input, dtype=str, keep_default_na=False)

    # Determine columns
    target_columns = []
    if args.column:
        target_columns = [args.column]
    elif args.columns:
        target_columns = args.columns
    else:
        target_columns = list(df.columns)

    # Parse examples
    examples = None
    if args.examples:
        examples = []
        for ex in args.examples:
            parts = ex.split(":", 1)
            if len(parts) == 2:
                examples.append((parts[0], parts[1]))

    # Build request
    if len(target_columns) == 1:
        col = target_columns[0]
        if col not in df.columns:
            print(f"Error: column '{col}' not found in {args.input}", file=sys.stderr)
            sys.exit(1)
        data = df[col].tolist()
        request_obj = TransformRequest(
            data=data,
            instruction=args.instruction,
            examples=examples,
            provider=args.provider,
            model=args.model,
        )
    else:
        # Multi-column
        for col in target_columns:
            if col not in df.columns:
                print(f"Error: column '{col}' not found in {args.input}", file=sys.stderr)
                sys.exit(1)
        data = df[target_columns].values.tolist()
        request_obj = TransformRequest(
            data=data,
            instruction=args.instruction,
            columns=target_columns,
            examples=examples,
            provider=args.provider,
            model=args.model,
        )

    # Transform
    print(f"Transforming {len(data)} rows...")
    result = transform(request_obj, config_path=args.config)

    if not result.success:
        print(f"Transformation failed: {result.error}", file=sys.stderr)
        sys.exit(1)

    # Write output
    if len(target_columns) == 1:
        df[target_columns[0]] = result.data
    else:
        for i, col in enumerate(target_columns):
            df[col] = [row[i] if isinstance(row, list) else row for row in result.data]

    df.to_csv(args.output, index=False)
    print(f"Output saved to {args.output}")
    print(f"  Items: {result.input_count} → {result.output_count}")
    print(f"  API calls: {result.api_calls} (retries: {result.retries})")
    print(f"  Time: {result.processing_time:.1f}s")
    if result.experiment_id:
        print(f"  Experiment: {result.experiment_id}")


if __name__ == "__main__":
    main()
