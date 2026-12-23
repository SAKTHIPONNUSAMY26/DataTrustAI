import numpy as np
import pandas as pd
import pytest

from src.anomaly_detection import LABEL_COLUMN, SCORE_COLUMN, anomaly_summary, detect_anomalies


def test_normal_data_returns_original_rows_and_classifications():
    data = pd.DataFrame({"value": np.arange(30, dtype=float), "group": ["a", "b"] * 15})
    result = detect_anomalies(data, contamination=0.1)

    assert len(result) == len(data)
    pd.testing.assert_frame_equal(result[data.columns], data)
    assert set(result[LABEL_COLUMN]) <= {"Normal", "Anomaly"}
    assert result[SCORE_COLUMN].notna().all()


def test_extreme_value_is_flagged():
    data = pd.DataFrame({"value": [10.0] * 29 + [10000.0]})
    result = detect_anomalies(data, contamination=0.05)

    assert result.iloc[-1][LABEL_COLUMN] == "Anomaly"
    assert result.iloc[-1][SCORE_COLUMN] < result.iloc[0][SCORE_COLUMN]


def test_missing_and_infinite_values_are_safe_and_preserved():
    data = pd.DataFrame({"value": [1.0, np.nan, 2.0, np.inf, 3.0, -np.inf, 4.0]})
    result = detect_anomalies(data)

    assert len(result) == len(data)
    assert result[SCORE_COLUMN].notna().all()
    pd.testing.assert_series_equal(result["value"], data["value"])


def test_small_or_non_numeric_data_returns_normal_rows_without_model_scores():
    one_row = detect_anomalies(pd.DataFrame({"x": [1.0]}))
    no_numeric = detect_anomalies(pd.DataFrame({"name": ["a", "b"]}))

    assert one_row[LABEL_COLUMN].tolist() == ["Normal"]
    assert one_row[SCORE_COLUMN].isna().all()
    assert no_numeric[LABEL_COLUMN].tolist() == ["Normal", "Normal"]
    assert no_numeric[SCORE_COLUMN].isna().all()


def test_empty_and_all_missing_numeric_columns_are_handled():
    empty = detect_anomalies(pd.DataFrame({"x": pd.Series(dtype=float)}))
    missing = detect_anomalies(pd.DataFrame({"x": [np.nan, np.nan]}))

    assert empty.empty
    assert missing[LABEL_COLUMN].tolist() == ["Normal", "Normal"]
    assert missing[SCORE_COLUMN].isna().all()


@pytest.mark.parametrize("value", [0, -0.1, 0.51, float("nan"), "bad"])
def test_invalid_contamination_is_rejected(value):
    with pytest.raises(ValueError, match="contamination"):
        detect_anomalies(pd.DataFrame({"x": [1, 2]}), contamination=value)


def test_invalid_input_and_summary():
    with pytest.raises(TypeError, match="DataFrame"):
        detect_anomalies([1, 2])
    summary = anomaly_summary(detect_anomalies(pd.DataFrame({"x": np.arange(20)})))
    assert summary["total_records"] == 20
    assert summary["normal_records"] + summary["anomaly_count"] == 20
    assert 0 <= summary["anomaly_percentage"] <= 100
