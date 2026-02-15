# LLM Data Transformer v2

A Python framework for **LLM-native data transformation**: the model receives raw data + a natural language instruction and returns the transformed data directly. The LLM is the transformation engine — it does not write code that performs the transformation.

**Research context**: Doctoral thesis investigating whether LLMs can reliably perform data preparation tasks traditionally requiring custom ETL code, starting with value standardization and harmonization.

## Setup

```bash
# 1. Clone and enter the project
cd llm-data-transformer-v2

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up API keys
cp .env.example .env
# Edit .env with your actual API keys
```

## Quick Start

### Python API

```python
from src import transform, TransformRequest

result = transform(TransformRequest(
    data=["los angeles", "SAN FRAN", "new york"],
    instruction="Standardize city names to proper Title Case"
))

print(result.data)  # ["Los Angeles", "San Francisco", "New York"]
```

### With few-shot examples

```python
result = transform(TransformRequest(
    data=["CA", "california", "calif.", "CALIFORNIA"],
    instruction="Standardize US state representations to 2-letter abbreviation",
    examples=[("California", "CA"), ("new york", "NY"), ("tex.", "TX")]
))
```

### CLI

```bash
# Transform a CSV column
python -m src.transformer \
  --input datasets/hospital_dirty.csv \
  --instruction "Standardize state to 2-letter code" \
  --column State \
  --provider anthropic \
  --output result.csv

# Evaluate against ground truth
python -m src.evaluator result.csv datasets/hospital_ground_truth.csv
```

## Project Structure

```
├── config.yaml              # All configuration
├── prompts/                 # Jinja2 prompt templates (the core)
│   ├── system.txt           # System prompt
│   ├── transform_batch.txt  # Batch transformation template
│   └── transform_single.txt # Single-item template
├── src/
│   ├── __init__.py          # Public API: transform(), TransformRequest, TransformResult
│   ├── transformer.py       # Main entry point
│   ├── llm_client.py        # Unified LLM client (OpenAI, Anthropic, Mistral, Ollama)
│   ├── prompt_engine.py     # Template loader/renderer
│   ├── parser.py            # LLM response parser
│   ├── chunker.py           # Data chunking
│   └── evaluator.py         # Accuracy evaluation
├── datasets/                # Test datasets
├── experiments/             # Auto-saved experiment results
├── notebooks/               # Jupyter notebooks
└── tests/                   # Unit tests
```

## Configuration

All settings live in `config.yaml`. Key options:

- **default_provider**: Which LLM to use (`openai`, `anthropic`, `mistral`, `ollama`)
- **chunking.max_items_per_chunk**: How many items per API call (default: 50)
- **processing.mode**: `batch` (default) or `single` item processing
- **validation.strict_count**: Enforce `len(input) == len(output)`

## Running Tests

```bash
pytest tests/ -v
```

## Supported Providers

| Provider | Model | JSON Mode |
|----------|-------|-----------|
| OpenAI | gpt-4o | Native (`response_format`) |
| Anthropic | claude-sonnet-4-5-20250929 | Prompt-based |
| Mistral | mistral-large-latest | Prompt-based |
| Ollama (local) | llama3.1:8b (configurable) | Prompt-based |

For Ollama, no API key is required. Ensure the local Ollama server is running:

```bash
ollama serve
```
