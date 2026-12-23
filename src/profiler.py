"""Profile a pandas dataset without changing its contents."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype


_TOP_VALUE_LIMIT = 5


def _finite_number(value: Any) -> float | None:
    """Convert a statistic to a regular finite float, or None when undefined."""
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _numeric_summary(series: pd.Series) -> dict[str, int | float | None]:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return {
        "count": int(values.size),
        "mean": _finite_number(values.mean()),
        "median": _finite_number(values.median()),
        "standard_deviation": _finite_number(values.std()),
        "minimum": _finite_number(values.min()),
        "maximum": _finite_number(values.max()),
    }


def _categorical_summary(series: pd.Series) -> list[dict[str, Any]]:
    """Return the five most common non-missing values and their frequencies."""
    present = series.dropna()
    if present.empty:
        return []

    frequencies = present.value_counts(dropna=True).head(_TOP_VALUE_LIMIT)
    denominator = len(present)
    return [
        {
            "value": value,
            "frequency": int(frequency),
            "percentage": float(frequency / denominator * 100),
        }
        for value, frequency in frequencies.items()
    ]


def _duplicate_count(data: pd.DataFrame) -> int:
    """Count repeated rows; support unusual in-memory values as a safe fallback."""
    if data.empty or data.shape[1] == 0:
        return 0
    try:
        return int(data.duplicated().sum())
    except TypeError:
        # CSV cells are normally scalar, but callers can also pass lists/dicts.
        # A representation per cell gives those unusual values a stable comparison.
        normalized = data.apply(
            lambda column: column.map(
                lambda value: repr(value) if isinstance(value, (list, dict, set)) else value
            )
        )
        return int(normalized.duplicated().sum())


def profile_dataset(data: pd.DataFrame) -> dict[str, Any]:
    """Return dimensions, column summaries, duplicate metrics, and a quality score.

    The score is a simple, explainable heuristic from 0 to 100. Missing cells
    account for 70% of the penalty and repeated rows account for 30%. For
    example, 10% missing cells and 5% duplicate rows produce a score of 91.5.
    An empty dataset has no measurable quality score, so its score is ``None``.
    The input DataFrame is only read and is never modified.
    """
    row_count, column_count = data.shape
    total_cells = row_count * column_count
    duplicate_rows = _duplicate_count(data)
    duplicate_percentage = duplicate_rows / row_count * 100 if row_count else 0.0
    total_missing = int(data.isna().sum().sum())
    missing_cell_percentage = total_missing / total_cells if total_cells else 0.0

    missing_values: dict[Any, dict[str, int | float]] = {}
    data_types: dict[Any, str] = {}
    unique_values: dict[Any, int] = {}
    numerical_summaries: dict[Any, dict[str, int | float | None]] = {}
    categorical_summaries: dict[Any, list[dict[str, Any]]] = {}

    for column in data.columns:
        series = data[column]
        missing_count = int(series.isna().sum())
        missing_values[column] = {
            "count": missing_count,
            "percentage": missing_count / row_count * 100 if row_count else 0.0,
        }
        data_types[column] = str(series.dtype)
        unique_values[column] = int(series.nunique(dropna=True))

        if is_numeric_dtype(series.dtype) and not is_bool_dtype(series.dtype):
            numerical_summaries[column] = _numeric_summary(series)
        else:
            categorical_summaries[column] = _categorical_summary(series)

    has_data = row_count > 0 and column_count > 0
    quality_score = (
        round(
            max(
                0.0,
                100.0
                - 70.0 * missing_cell_percentage
                - 30.0 * duplicate_rows / row_count,
            ),
            2,
        )
        if has_data
        else None
    )

    return {
        "rows": row_count,
        "columns": column_count,
        "missing_values": missing_values,
        "total_missing_values": total_missing,
        "duplicate_rows": {
            "count": duplicate_rows,
            "percentage": duplicate_percentage,
        },
        "data_types": data_types,
        "unique_values": unique_values,
        "numerical_summaries": numerical_summaries,
        "categorical_summaries": categorical_summaries,
        "quality_score": quality_score,
        "quality_score_rules": {
            "description": (
                "Start at 100; subtract 70 points multiplied by the fraction "
                "of missing cells, then subtract 30 points multiplied by the "
                "fraction of rows that are duplicates. The result is clamped "
                "to 0–100. Empty datasets are not scored."
            ),
            "missing_cells_weight": 70,
            "duplicate_rows_weight": 30,
        },
    }
