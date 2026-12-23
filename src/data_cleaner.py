"""Previewable, non-destructive data cleaning helpers."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype


NumericStrategy = Literal["mean", "median"]


def inspect_data(data: pd.DataFrame) -> dict[str, Any]:
    """Describe missing, infinite, duplicate and suspicious string values."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if not data.columns.is_unique:
        raise ValueError("data must have unique column names")

    missing = {column: int(data[column].isna().sum()) for column in data.columns if data[column].isna().any()}
    infinite: dict[Any, int] = {}
    for column in data.columns:
        if is_numeric_dtype(data[column].dtype) and not is_bool_dtype(data[column].dtype):
            count = int(np.isinf(pd.to_numeric(data[column], errors="coerce")).sum())
            if count:
                infinite[column] = count
    padded: dict[Any, int] = {}
    mixed_types: dict[Any, list[str]] = {}
    for column in data.columns:
        values = data[column].dropna()
        value_types = {type(value).__name__ for value in values}
        if len(value_types) > 1:
            mixed_types[column] = sorted(value_types)
        if values.map(lambda value: isinstance(value, str)).any():
            count = int(values.map(lambda value: isinstance(value, str) and value != value.strip()).sum())
            if count:
                padded[column] = count
    return {
        "missing_by_column": missing,
        "missing_cells": sum(missing.values()),
        "infinite_by_column": infinite,
        "infinite_values": sum(infinite.values()),
        "duplicate_rows": int(data.duplicated().sum()) if len(data) and len(data.columns) else 0,
        "padded_strings_by_column": padded,
        "padded_string_values": sum(padded.values()),
        "mixed_types_by_column": mixed_types,
    }


def clean_dataset(
    data: pd.DataFrame,
    *,
    numeric_strategy: NumericStrategy = "median",
    remove_duplicates: bool = False,
    replace_infinite: bool = True,
    trim_whitespace: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return a cleaned copy and a transparent count of proposed changes.

    Numeric missing values use the selected mean/median strategy, categorical
    missing values use the mode, and columns without a usable fill value remain
    missing. Infinite values become missing before imputation when enabled.
    Anomalies are deliberately never removed by this function.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if not data.columns.is_unique:
        raise ValueError("data must have unique column names")
    if numeric_strategy not in ("mean", "median"):
        raise ValueError("numeric_strategy must be 'mean' or 'median'")

    before = inspect_data(data)
    cleaned = data.copy(deep=True)
    changed: dict[str, Any] = {
        "numeric_strategy": numeric_strategy,
        "missing_filled_by_column": {},
        "infinite_replaced_by_column": {},
        "whitespace_trimmed_by_column": {},
        "duplicate_rows_removed": 0,
        "anomalies_removed": 0,
    }

    if replace_infinite:
        for column in cleaned.columns:
            if is_numeric_dtype(cleaned[column].dtype) and not is_bool_dtype(cleaned[column].dtype):
                mask = np.isinf(pd.to_numeric(cleaned[column], errors="coerce"))
                count = int(mask.sum())
                if count:
                    cleaned.loc[mask, column] = np.nan
                    changed["infinite_replaced_by_column"][column] = count

    for column in cleaned.columns:
        series = cleaned[column]
        missing_count = int(series.isna().sum())
        if not missing_count:
            continue
        if is_numeric_dtype(series.dtype) and not is_bool_dtype(series.dtype):
            values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            fill_value = values.mean() if numeric_strategy == "mean" else values.median()
        else:
            modes = series.dropna().mode()
            fill_value = modes.iloc[0] if not modes.empty else None
        if fill_value is not None and pd.notna(fill_value):
            cleaned[column] = series.fillna(fill_value)
            changed["missing_filled_by_column"][column] = missing_count

    if trim_whitespace:
        for column in cleaned.columns:
            series = cleaned[column]
            string_mask = series.map(lambda value: isinstance(value, str))
            if string_mask.any():
                original = series.loc[string_mask]
                trimmed = original.map(str.strip)
                count = int(original.ne(trimmed).sum())
                if count:
                    cleaned.loc[string_mask, column] = trimmed
                    changed["whitespace_trimmed_by_column"][column] = count

    if remove_duplicates and len(cleaned) and len(cleaned.columns):
        before_rows = len(cleaned)
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        changed["duplicate_rows_removed"] = before_rows - len(cleaned)

    changed["rows_before"] = len(data)
    changed["rows_after"] = len(cleaned)
    changed["cells_changed_or_filled"] = (
        sum(changed["missing_filled_by_column"].values())
        + sum(changed["infinite_replaced_by_column"].values())
        + sum(changed["whitespace_trimmed_by_column"].values())
    )
    return cleaned, {"before": before, "after": inspect_data(cleaned), "changes": changed}
