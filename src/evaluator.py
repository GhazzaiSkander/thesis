"""Evaluate transformation accuracy against ground truth."""

import argparse
import sys
from typing import Any, Dict, List, Optional

import pandas as pd


def evaluate(
    predicted: List[str],
    ground_truth: List[str],
    columns: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compare predicted values against ground truth at cell level.

    Args:
        predicted: List of predicted (transformed) values.
        ground_truth: List of expected correct values.
        columns: Optional column names for per-column breakdown.

    Returns:
        Dictionary with accuracy metrics:
        - overall_accuracy: float
        - total_cells: int
        - correct_cells: int
        - per_column: dict (if columns provided)
        - errors: list of mismatched (index, predicted, expected) triples
    """
    if len(predicted) != len(ground_truth):
        raise ValueError(
            f"Length mismatch: predicted has {len(predicted)} items, "
            f"ground truth has {len(ground_truth)}"
        )

    total = len(predicted)
    correct = 0
    errors = []

    for i, (pred, gt) in enumerate(zip(predicted, ground_truth)):
        pred_norm = _normalize(pred)
        gt_norm = _normalize(gt)
        if pred_norm == gt_norm:
            correct += 1
        else:
            errors.append({
                "index": i,
                "predicted": str(pred),
                "expected": str(gt),
            })

    result: Dict[str, Any] = {
        "overall_accuracy": correct / total if total > 0 else 0.0,
        "total_cells": total,
        "correct_cells": correct,
        "errors": errors,
    }

    if columns:
        result["per_column"] = _per_column_accuracy(predicted, ground_truth, columns)

    return result


def evaluate_csv(
    predicted_path: str,
    ground_truth_path: str,
    columns: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Load two CSVs and evaluate cell-level accuracy.

    Args:
        predicted_path: Path to the predicted/transformed CSV.
        ground_truth_path: Path to the ground truth CSV.
        columns: Specific columns to evaluate. If None, evaluates all columns.

    Returns:
        Dictionary with accuracy metrics.
    """
    pred_df = pd.read_csv(predicted_path, dtype=str, keep_default_na=False)
    gt_df = pd.read_csv(ground_truth_path, dtype=str, keep_default_na=False)

    eval_columns = columns or list(gt_df.columns)

    # Ensure columns exist in both DataFrames
    missing_pred = [c for c in eval_columns if c not in pred_df.columns]
    missing_gt = [c for c in eval_columns if c not in gt_df.columns]
    if missing_pred:
        raise ValueError(f"Columns missing from predicted CSV: {missing_pred}")
    if missing_gt:
        raise ValueError(f"Columns missing from ground truth CSV: {missing_gt}")

    if len(pred_df) != len(gt_df):
        raise ValueError(
            f"Row count mismatch: predicted has {len(pred_df)} rows, "
            f"ground truth has {len(gt_df)} rows"
        )

    # Flatten cells across selected columns
    pred_values = []
    gt_values = []
    for col in eval_columns:
        pred_values.extend(pred_df[col].tolist())
        gt_values.extend(gt_df[col].tolist())

    return evaluate(pred_values, gt_values, columns=eval_columns)


def _per_column_accuracy(
    predicted: List[str],
    ground_truth: List[str],
    columns: List[str],
) -> Dict[str, Dict[str, Any]]:
    """Compute per-column accuracy when values are flattened column-by-column."""
    n_items = len(predicted)
    n_cols = len(columns)
    if n_cols == 0:
        return {}

    items_per_col = n_items // n_cols
    result = {}

    for col_idx, col_name in enumerate(columns):
        start = col_idx * items_per_col
        end = start + items_per_col
        col_pred = predicted[start:end]
        col_gt = ground_truth[start:end]

        col_correct = sum(
            1
            for p, g in zip(col_pred, col_gt)
            if _normalize(p) == _normalize(g)
        )
        col_errors = [
            {"index": i, "predicted": str(p), "expected": str(g)}
            for i, (p, g) in enumerate(zip(col_pred, col_gt))
            if _normalize(p) != _normalize(g)
        ]

        result[col_name] = {
            "accuracy": col_correct / items_per_col if items_per_col > 0 else 0.0,
            "total": items_per_col,
            "correct": col_correct,
            "errors": col_errors,
        }

    return result


def _normalize(value: Any) -> str:
    """Normalize a value for comparison: lowercase, strip whitespace."""
    return str(value).strip().lower()


def main():
    """CLI entry point for evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate transformation accuracy against ground truth."
    )
    parser.add_argument("predicted", help="Path to predicted/transformed CSV")
    parser.add_argument("ground_truth", help="Path to ground truth CSV")
    parser.add_argument(
        "--columns",
        nargs="*",
        help="Specific columns to evaluate (default: all)",
    )
    args = parser.parse_args()

    metrics = evaluate_csv(args.predicted, args.ground_truth, columns=args.columns)

    print(f"Overall accuracy: {metrics['overall_accuracy']:.1%}")
    print(f"Correct cells:    {metrics['correct_cells']}/{metrics['total_cells']}")

    if "per_column" in metrics:
        print("\nPer-column accuracy:")
        for col, col_metrics in metrics["per_column"].items():
            print(f"  {col}: {col_metrics['accuracy']:.1%} ({col_metrics['correct']}/{col_metrics['total']})")

    if metrics["errors"]:
        n_show = min(10, len(metrics["errors"]))
        print(f"\nFirst {n_show} errors:")
        for err in metrics["errors"][:n_show]:
            print(f"  [{err['index']}] predicted={err['predicted']!r}  expected={err['expected']!r}")

    return 0 if metrics["overall_accuracy"] == 1.0 else 1


if __name__ == "__main__":
    sys.exit(main())
