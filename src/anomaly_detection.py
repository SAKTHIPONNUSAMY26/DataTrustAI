"""Isolation Forest anomaly detection for numeric DataFrame columns."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn.ensemble import IsolationForest


LABEL_COLUMN = "Anomaly Label"
SCORE_COLUMN = "Anomaly Score"


def detect_anomalies(
    data: pd.DataFrame, contamination: float | str = 0.05, random_state: int = 42
) -> pd.DataFrame:
    """Return a copy of *data* with Normal/Anomaly labels and decision scores.

    Numeric columns with no finite observations are ignored. Missing and infinite
    values are median-imputed for modelling; original values remain in the output.
    Scores are Isolation Forest decision_function values (lower means more unusual).
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if LABEL_COLUMN in data.columns or SCORE_COLUMN in data.columns:
        raise ValueError(f"Input columns may not use reserved names: {LABEL_COLUMN!r}, {SCORE_COLUMN!r}")
    if contamination != "auto":
        if isinstance(contamination, bool) or not isinstance(contamination, (int, float)):
            raise ValueError("contamination must be 'auto' or a number in (0, 0.5]")
        if not math.isfinite(float(contamination)) or not 0 < float(contamination) <= 0.5:
            raise ValueError("contamination must be 'auto' or a number in (0, 0.5]")

    result = data.copy()
    result[LABEL_COLUMN] = "Normal"
    result[SCORE_COLUMN] = np.nan
    if len(data) < 2:
        return result

    numeric_columns = [
        column for column in data.columns
        if is_numeric_dtype(data[column].dtype) and not is_bool_dtype(data[column].dtype)
    ]
    if not numeric_columns:
        return result

    features = data[numeric_columns].replace([np.inf, -np.inf], np.nan)
    features = features.apply(pd.to_numeric, errors="coerce")
    features = features.loc[:, features.notna().any(axis=0)]
    if features.empty:
        return result
    features = features.fillna(features.median())
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        return result

    model = IsolationForest(contamination=contamination, random_state=random_state)
    predictions = model.fit_predict(features)
    scores = model.decision_function(features)
    result[LABEL_COLUMN] = np.where(predictions == -1, "Anomaly", "Normal")
    result[SCORE_COLUMN] = scores.astype(float)
    return result


def anomaly_summary(results: pd.DataFrame) -> dict[str, Any]:
    """Summarize a result produced by :func:`detect_anomalies`."""
    total = len(results)
    anomalies = int((results[LABEL_COLUMN] == "Anomaly").sum())
    return {
        "total_records": total,
        "normal_records": total - anomalies,
        "anomaly_count": anomalies,
        "anomaly_percentage": anomalies / total * 100 if total else 0.0,
    }
