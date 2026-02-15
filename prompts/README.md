# Prompt Templates

This directory contains the Jinja2 prompt templates that drive the LLM data transformer.

## Files

- **system.txt** — System prompt defining the LLM's role and output rules. Sent as the system message with every API call.
- **transform_batch.txt** — Template for batch transformations (multiple items per call). This is the default mode.
- **transform_single.txt** — Template for single-item transformations. Use when batch mode produces inconsistent results.

## Template Variables

### transform_batch.txt
| Variable | Type | Description |
|----------|------|-------------|
| `instruction` | str | Natural language transformation instruction |
| `examples` | list of (input, output) tuples | Few-shot examples (optional) |
| `knowledge` | str | Additional context (optional) |
| `columns` | list of str | Column names for multi-column data (optional) |
| `data` | list | The input data to transform |

### transform_single.txt
| Variable | Type | Description |
|----------|------|-------------|
| `instruction` | str | Natural language transformation instruction |
| `examples` | list of (input, output) tuples | Few-shot examples (optional) |
| `item` | any | Single input item to transform |

## Modifying Templates

Templates use [Jinja2](https://jinja.palletsprojects.com/) syntax. Key features:
- `{{ variable }}` — Insert a variable
- `{% if condition %}...{% endif %}` — Conditional blocks
- `{% for item in list %}...{% endfor %}` — Loops
- `{{ data | tojson }}` — Convert to JSON string
- `{{ list | join(', ') }}` — Join list items

When modifying templates, keep in mind:
1. The system prompt must always instruct the LLM to return a JSON array
2. The batch template must include `{{ data | length }}` to reinforce the count constraint
3. Test changes on a small dataset before running full experiments
