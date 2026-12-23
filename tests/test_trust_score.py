import numpy as np
import pandas as pd
import pytest

from src.anomaly_detection import LABEL_COLUMN, detect_anomalies
from src.trust_score import DEFAULT_WEIGHTS, calculate_trust_score


def test_clean_dataset_scores_all_dimensions_perfectly():
    data = pd.DataFrame({"amount": [10, 20, 30], "label": ["a", "b", "c"]})
    normal_results = pd.DataFrame({LABEL_COLUMN: ["Normal"] * len(data)})
    score = calculate_trust_score(data, anomaly_results=normal_results)

    assert score["dimensions"] == {name: 100.0 for name in DEFAULT_WEIGHTS}
    assert score["overall_score"] == 100.0


def test_completeness_and_uniqueness_use_profile_metrics():
    data = pd.DataFrame({"a": [1, 1, None, 3], "b": ["x", "x", "y", "z"]})
    profile = {
        "total_missing_values": 1,
        "duplicate_rows": {"percentage": 25.0},
    }
    anomalies = pd.DataFrame({LABEL_COLUMN: ["Normal"] * 4})
    score = calculate_trust_score(data, profile=profile, anomaly_results=anomalies)

    assert score["dimensions"]["completeness"] == 87.5
    assert score["dimensions"]["uniqueness"] == 75.0


def test_validity_detects_infinite_and_unparseable_numeric_text():
    data = pd.DataFrame({"measure": [1.0, np.inf, 3.0], "text_number": ["1", "bad", "3"]})
    result = calculate_trust_score(data)

    assert result["details"]["validity_issues"] == 2
    assert result["dimensions"]["validity"] < 100


def test_consistency_detects_padded_and_mixed_type_values():
    data = pd.DataFrame({"value": ["ok", " padded ", 4]})
    result = calculate_trust_score(data)

    assert result["details"]["consistency_issues"] >= 2
    assert result["dimensions"]["consistency"] < 100


def test_anomaly_free_score_reuses_phase_three_results():
    data = pd.DataFrame({"x": [1, 2, 3, 4]})
    anomalies = detect_anomalies(data, contamination=0.25)
    result = calculate_trust_score(data, anomaly_results=anomalies)
    pct = (anomalies[LABEL_COLUMN] == "Anomaly").mean() * 100

    assert result["dimensions"]["anomaly_free"] == pytest.approx(100 - pct)


def test_custom_weights_are_normalized_and_overall_is_weighted():
    weights = {"completeness": 5, "validity": 0, "consistency": 0, "uniqueness": 0, "anomaly_free": 0}
    result = calculate_trust_score(pd.DataFrame({"x": [1, None]}), weights=weights)

    assert result["weights"]["completeness"] == 1
    assert result["overall_score"] == result["dimensions"]["completeness"]


def test_empty_and_no_column_datasets_are_safe():
    empty = calculate_trust_score(pd.DataFrame())
    no_columns = calculate_trust_score(pd.DataFrame(index=range(3)))

    assert empty["overall_score"] == 0
    assert no_columns["overall_score"] == 0
    assert all(0 <= value <= 100 for value in empty["dimensions"].values())


@pytest.mark.parametrize("value", [[], {"x": 1}, "bad"])
def test_non_dataframe_input_is_rejected(value):
    with pytest.raises(TypeError, match="DataFrame"):
        calculate_trust_score(value)


def test_bad_weights_or_misaligned_anomaly_results_are_rejected():
    data = pd.DataFrame({"x": [1, 2]})
    with pytest.raises(ValueError, match="weights"):
        calculate_trust_score(data, weights={"completeness": 1})
    with pytest.raises(ValueError, match="one result per"):
        calculate_trust_score(data, anomaly_results=pd.DataFrame({LABEL_COLUMN: ["Normal"]}))
