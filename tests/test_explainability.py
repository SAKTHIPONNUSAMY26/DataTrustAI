import numpy as np
import pandas as pd
import pytest

from src.anomaly_detection import LABEL_COLUMN, SCORE_COLUMN, detect_anomalies
from src.explainability import explain_data_quality
from src.trust_score import calculate_trust_score


def test_explanations_cover_dimensions_and_overall_score():
    data = pd.DataFrame({"amount": [1.0, np.nan, 3.0, np.inf], "name": [" a ", "b", "b", "b"]})
    anomalies = detect_anomalies(data, contamination=0.25)
    score = calculate_trust_score(data, anomaly_results=anomalies)

    result = explain_data_quality(data, score, anomalies)

    assert "score is" in result["overall_explanation"]
    assert set(result["dimension_reasons"]) == {
        "completeness", "validity", "consistency", "uniqueness", "anomaly_free"
    }
    assert all(reason for reason in result["dimension_reasons"].values())


def test_columns_are_ranked_and_recommendations_map_to_cleaning_controls():
    data = pd.DataFrame({
        "problem": [None, None, " padded ", "2", "bad", "bad"],
        "numeric": [np.inf, 2.0, 3.0, 4.0, 5.0, 6.0],
        "other": [1, 2, 3, 4, 5, 6],
    })
    anomalies = pd.DataFrame({LABEL_COLUMN: ["Normal"] * len(data), SCORE_COLUMN: [0.1] * len(data)})
    score = calculate_trust_score(data, anomaly_results=anomalies)

    result = explain_data_quality(data, score, anomalies)

    assert result["columns_by_issues"][0]["column"] == "problem"
    priorities = [item["severity"] for item in result["recommendations"]]
    assert priorities == sorted(priorities, key={"high": 0, "medium": 1, "low": 2, "review": 3}.get)
    assert {item["cleaning_control"] for item in result["recommendations"]} >= {
        "numeric_strategy", "replace_infinite", "trim_whitespace"
    }


def test_anomaly_context_uses_scores_and_numeric_values_without_calling_error():
    data = pd.DataFrame({"x": [0.0] * 9 + [100.0], "y": np.arange(10, dtype=float)})
    anomalies = detect_anomalies(data, contamination=0.1)
    score = calculate_trust_score(data, anomaly_results=anomalies)

    result = explain_data_quality(data, score, anomalies)

    assert result["anomaly_explanations"]
    explanation = result["anomaly_explanations"][0]
    assert explanation["anomaly_score"] is not None
    assert explanation["numerical_context"][0]["column"] == "x"
    assert "not model feature attributions or proof of an error" in explanation["explanation"]


def test_empty_dataset_returns_safe_explanation_and_no_recommendations():
    data = pd.DataFrame()
    anomalies = detect_anomalies(data)
    score = calculate_trust_score(data, anomaly_results=anomalies)

    result = explain_data_quality(data, score, anomalies)

    assert "no cells" in result["overall_explanation"]
    assert result["columns_by_issues"] == []
    assert result["recommendations"] == []


def test_invalid_inputs_are_rejected():
    data = pd.DataFrame({"x": [1, 2]})
    anomalies = detect_anomalies(data)
    with pytest.raises(TypeError, match="DataFrame"):
        explain_data_quality([1, 2], calculate_trust_score(data, anomaly_results=anomalies), anomalies)
    with pytest.raises(ValueError, match="dimension scores"):
        explain_data_quality(data, {}, anomalies)
    with pytest.raises(ValueError, match="one row per"):
        explain_data_quality(data, calculate_trust_score(data, anomaly_results=anomalies), anomalies.iloc[:1])
