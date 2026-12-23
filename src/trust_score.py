"""Transparent five-dimension data trust scoring."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.anomaly_detection import LABEL_COLUMN, anomaly_summary, detect_anomalies
from src.profiler import profile_dataset


DEFAULT_WEIGHTS = {
    "completeness": 0.30,
    "validity": 0.25,
    "consistency": 0.20,
    "uniqueness": 0.15,
    "anomaly_free": 0.10,
}


def _bounded_score(bad: int, denominator: int) -> float:
    return round(100.0 * (1 - min(bad, denominator) / denominator), 2) if denominator else 100.0


def _mixed_type_count(data: pd.DataFrame) -> int:
    count = 0
    for column in data.columns:
        values = data[column].dropna()
        if len({type(value) for value in values}) > 1:
            count += sum(1 for value in values if isinstance(value, str))
    return count


def calculate_trust_score(
    data: pd.DataFrame,
    *,
    profile: Mapping[str, Any] | None = None,
    anomaly_results: pd.DataFrame | None = None,
    weights: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Calculate dimension scores and a weighted overall score for a DataFrame.

    Validity defects are infinite numeric values and unparseable non-empty values
    in object/string columns that otherwise contain numeric values. Consistency
    defects are padded strings and string values in columns mixing scalar types.
    Missing cells are excluded from the validity/consistency denominators.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if not data.columns.is_unique:
        raise ValueError("data must have unique column names")
    active_weights = dict(DEFAULT_WEIGHTS if weights is None else weights)
    if set(active_weights) != set(DEFAULT_WEIGHTS):
        raise ValueError(f"weights must contain exactly: {', '.join(DEFAULT_WEIGHTS)}")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0 for value in active_weights.values()):
        raise ValueError("weights must be finite non-negative numbers")
    weight_total = sum(active_weights.values())
    if weight_total <= 0:
        raise ValueError("weights must have a positive total")
    active_weights = {key: value / weight_total for key, value in active_weights.items()}

    profile = profile_dataset(data) if profile is None else profile
    if not isinstance(profile, Mapping):
        raise TypeError("profile must be a mapping returned by profile_dataset")
    cells = len(data) * len(data.columns)
    missing = int(profile.get("total_missing_values", data.isna().sum().sum()))
    completeness = _bounded_score(missing, cells)

    nonmissing_cells = int(data.notna().sum().sum())
    validity_bad = 0
    consistency_bad = 0
    for column in data.columns:
        series = data[column]
        present = series.dropna()
        if pd.api.types.is_numeric_dtype(series.dtype):
            validity_bad += int((~np.isfinite(pd.to_numeric(present, errors="coerce"))).sum())
        elif len(present):
            converted = pd.to_numeric(present, errors="coerce")
            if converted.notna().any():
                validity_bad += int(converted.isna().sum())
        strings = present[present.map(lambda value: isinstance(value, str))]
        consistency_bad += int(strings.map(lambda value: value != value.strip()).sum())
        if len({type(value) for value in present}) > 1:
            consistency_bad += int(sum(isinstance(value, str) for value in present))

    validity = _bounded_score(validity_bad, nonmissing_cells)
    consistency = _bounded_score(consistency_bad, nonmissing_cells)
    duplicates = profile.get("duplicate_rows", {}).get("percentage", 0.0)
    uniqueness = round(max(0.0, 100.0 - float(duplicates)), 2)

    if anomaly_results is None:
        anomaly_results = detect_anomalies(data)
    if not isinstance(anomaly_results, pd.DataFrame) or LABEL_COLUMN not in anomaly_results:
        raise ValueError("anomaly_results must be a DataFrame returned by detect_anomalies")
    if len(anomaly_results) != len(data):
        raise ValueError("anomaly_results must contain one result per input record")
    anomaly_pct = anomaly_summary(anomaly_results)["anomaly_percentage"]
    anomaly_free = round(max(0.0, 100.0 - anomaly_pct), 2)

    dimensions = {
        "completeness": completeness,
        "validity": validity,
        "consistency": consistency,
        "uniqueness": uniqueness,
        "anomaly_free": anomaly_free,
    }
    overall = round(sum(dimensions[name] * active_weights[name] for name in dimensions), 2)
    if cells == 0:
        overall = 0.0
    return {
        "overall_score": overall,
        "dimensions": dimensions,
        "weights": active_weights,
        "details": {
            "total_cells": cells,
            "missing_cells": missing,
            "validity_issues": validity_bad,
            "consistency_issues": consistency_bad,
            "duplicate_percentage": float(duplicates),
            "anomaly_percentage": float(anomaly_pct),
        },
        "methodology": {
            "completeness": "100 - missing cells / total cells × 100",
            "validity": "100 - detectable invalid non-missing cells / non-missing cells × 100; detects infinities and mixed numeric-text parse failures",
            "consistency": "100 - padded strings and strings in mixed-type columns / non-missing cells × 100",
            "uniqueness": "100 - duplicate row percentage",
            "anomaly_free": "100 - Isolation Forest anomaly percentage",
            "overall": "Sum of each dimension score multiplied by its normalized weight",
        },
    }
