"""Rule-based explanations and recommendations based on measured dataset issues."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from src.anomaly_detection import LABEL_COLUMN, SCORE_COLUMN, anomaly_summary


def _score_reason(name: str, score: float, details: Mapping[str, Any]) -> str:
    if name == "completeness":
        return f"{details.get('missing_cells', 0)} missing cells reduce completeness to {score:.1f}/100."
    if name == "validity":
        return f"{details.get('validity_issues', 0)} detectable invalid values reduce validity to {score:.1f}/100."
    if name == "consistency":
        return f"{details.get('consistency_issues', 0)} detected format or mixed-type issues reduce consistency to {score:.1f}/100."
    if name == "uniqueness":
        return f"{details.get('duplicate_percentage', 0):.1f}% of rows are duplicates, giving uniqueness {score:.1f}/100."
    return f"{details.get('anomaly_percentage', 0):.1f}% of records were flagged as unusual, giving anomaly-free score {score:.1f}/100."


def _anomaly_context(data: pd.DataFrame, anomaly_results: pd.DataFrame) -> list[dict[str, Any]]:
    if LABEL_COLUMN not in anomaly_results.columns:
        return []
    anomaly_positions = np.flatnonzero(anomaly_results[LABEL_COLUMN].eq("Anomaly").to_numpy())
    numeric_columns = [
        col for col in data.columns
        if is_numeric_dtype(data[col].dtype) and not is_bool_dtype(data[col].dtype)
    ]
    explanations = []
    for position in anomaly_positions:
        row = data.iloc[position]
        deviations = []
        for column in numeric_columns:
            values = pd.to_numeric(data[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            value = row[column]
            if not len(values) or pd.isna(value) or not np.isfinite(value):
                continue
            median = float(values.median())
            q1, q3 = values.quantile([0.25, 0.75]).tolist()
            spread = float(q3 - q1)
            if spread == 0:
                spread = float(values.std())
            if spread > 0:
                deviations.append((abs(float(value) - median) / spread, str(column), value, median))
        deviations.sort(reverse=True, key=lambda item: item[0])
        score = anomaly_results.iloc[position].get(SCORE_COLUMN)
        notes = [
            {"column": column, "value": value, "median": median, "robust_deviation": round(deviation, 2)}
            for deviation, column, value, median in deviations[:3]
        ]
        explanations.append({
            "row_position": int(position),
            "anomaly_score": float(score) if pd.notna(score) and np.isfinite(score) else None,
            "numerical_context": notes,
            "explanation": (
                "Flagged as an unusual multivariate pattern. The listed numeric values differ from their column medians; "
                "these are context signals, not model feature attributions or proof of an error."
                if notes else "Flagged by Isolation Forest; there are no usable finite numeric values for a column comparison."
            ),
        })
    return explanations


def explain_data_quality(
    data: pd.DataFrame,
    trust_score: Mapping[str, Any],
    anomaly_results: pd.DataFrame,
) -> dict[str, Any]:
    """Explain score dimensions, issue-heavy columns, anomalies, and actions."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if not isinstance(trust_score, Mapping) or "dimensions" not in trust_score:
        raise ValueError("trust_score must contain dimension scores")
    if not isinstance(anomaly_results, pd.DataFrame) or len(anomaly_results) != len(data):
        raise ValueError("anomaly_results must be a DataFrame with one row per input record")

    dimensions = trust_score["dimensions"]
    details = trust_score.get("details", {})
    if not isinstance(dimensions, Mapping):
        raise ValueError("trust_score dimensions must be a mapping")
    reasons = {
        name: _score_reason(name, float(score), details)
        for name, score in dimensions.items()
        if name in {"completeness", "validity", "consistency", "uniqueness", "anomaly_free"}
    }
    overall = float(trust_score.get("overall_score", 0.0))
    weakest = sorted(dimensions.items(), key=lambda item: item[1])[:2]
    if not len(data) or not len(data.columns):
        overall_reason = "The dataset has no cells to assess, so the overall score is set to 0."
    elif overall >= 80:
        overall_reason = f"The score is {overall:.1f}/100. The strongest dimensions support the result; lowest scores are {', '.join(name.replace('_', ' ') for name, _ in weakest)}."
    elif overall >= 50:
        overall_reason = f"The score is {overall:.1f}/100. The largest measured deductions come from {', '.join(name.replace('_', ' ') for name, _ in weakest)}."
    else:
        overall_reason = f"The score is {overall:.1f}/100. Several dimensions have substantial measured issues, especially {', '.join(name.replace('_', ' ') for name, _ in weakest)}."

    duplicated = data.duplicated(keep=False) if len(data) and len(data.columns) else pd.Series(False, index=data.index)
    column_issues: list[dict[str, Any]] = []
    recommendations: list[dict[str, Any]] = []
    missing_cols = []
    infinite_cols = []
    padded_cols = []
    duplicate_rows = int(data.duplicated().sum()) if len(data) and len(data.columns) else 0

    for column in data.columns:
        series = data[column]
        missing = int(series.isna().sum())
        infinite = 0
        if is_numeric_dtype(series.dtype) and not is_bool_dtype(series.dtype):
            infinite = int(np.isinf(pd.to_numeric(series, errors="coerce")).sum())
        strings = series.dropna().map(lambda value: isinstance(value, str))
        padded = int(series.dropna().map(lambda value: isinstance(value, str) and value != value.strip()).sum())
        present = series.dropna()
        mixed = len({type(value) for value in present}) > 1
        numeric_parse = 0
        if len(present) and not is_numeric_dtype(series.dtype):
            parsed = pd.to_numeric(present, errors="coerce")
            if parsed.notna().any():
                numeric_parse = int(parsed.isna().sum())
        duplicated_values = int(duplicated.sum()) if duplicate_rows else 0
        issue_count = missing + infinite + padded + numeric_parse + int(mixed) + (duplicated_values if duplicate_rows else 0)
        if missing:
            missing_cols.append((column, missing))
        if infinite:
            infinite_cols.append((column, infinite))
        if padded:
            padded_cols.append((column, padded))
        column_issues.append({
            "column": str(column), "issue_count": issue_count, "missing": missing,
            "infinite": infinite, "padded_strings": padded, "numeric_parse_failures": numeric_parse,
            "mixed_types": mixed, "rows_participating_in_duplicates": duplicated_values,
        })

    column_issues.sort(key=lambda item: item["issue_count"], reverse=True)
    total_rows = max(len(data), 1)
    for column, count in missing_cols:
        recommendations.append({"severity": "high" if count / total_rows >= 0.2 else "medium", "issue": f"{count} missing value(s) in {column!r}.", "action": "Fill using the selected numeric mean/median or categorical mode in the cleaning preview.", "cleaning_control": "numeric_strategy"})
    for column, count in infinite_cols:
        recommendations.append({"severity": "high", "issue": f"{count} infinite value(s) in numeric column {column!r}.", "action": "Enable infinity replacement in the cleaning preview; values are converted to missing and then imputed when possible.", "cleaning_control": "replace_infinite"})
    if duplicate_rows:
        recommendations.append({"severity": "medium", "issue": f"{duplicate_rows} duplicate row(s) detected.", "action": "Review the duplicate rows and enable duplicate removal in the cleaning preview if appropriate.", "cleaning_control": "remove_duplicates"})
    for column, count in padded_cols:
        recommendations.append({"severity": "low", "issue": f"{count} whitespace-padded string value(s) in {column!r}.", "action": "Enable whitespace trimming in the cleaning preview.", "cleaning_control": "trim_whitespace"})
    for issue in column_issues:
        if issue["numeric_parse_failures"]:
            recommendations.append({"severity": "medium", "issue": f'{issue["numeric_parse_failures"]} non-numeric value(s) in numeric-like column {issue["column"]!r}.', "action": "Inspect and correct these values using the source domain rules; the cleaner will not guess their intended values.", "cleaning_control": None})
        if issue["mixed_types"]:
            recommendations.append({"severity": "low", "issue": f'Mixed value types were detected in {issue["column"]!r}.', "action": "Review representations and standardize only when the intended format is known.", "cleaning_control": None})
    anomaly_count = int((anomaly_results[LABEL_COLUMN] == "Anomaly").sum()) if LABEL_COLUMN in anomaly_results else 0
    if anomaly_count:
        recommendations.append({"severity": "review", "issue": f"{anomaly_count} record(s) were flagged as unusual by Isolation Forest.", "action": "Review their numeric context and anomaly scores; a flag is not proof of an incorrect record and no rows are removed automatically.", "cleaning_control": None})

    severity_order = {"high": 0, "medium": 1, "low": 2, "review": 3}
    recommendations.sort(key=lambda item: severity_order[item["severity"]])
    return {
        "overall_explanation": overall_reason,
        "dimension_reasons": reasons,
        "columns_by_issues": column_issues,
        "anomaly_explanations": _anomaly_context(data, anomaly_results),
        "recommendations": recommendations,
        "anomaly_summary": anomaly_summary(anomaly_results) if LABEL_COLUMN in anomaly_results else {"total_records": len(data), "anomaly_count": 0, "anomaly_percentage": 0.0},
    }
