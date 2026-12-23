import pandas as pd
import pytest

from src.profiler import profile_dataset


def test_profile_reports_dimensions_missing_values_and_duplicates():
    data = pd.DataFrame(
        {
            "score": [10, 10, None, 40],
            "group": ["A", "A", "B", None],
        }
    )
    original = data.copy(deep=True)

    profile = profile_dataset(data)

    assert profile["rows"] == 4
    assert profile["columns"] == 2
    assert profile["total_missing_values"] == 2
    assert profile["missing_values"] == {
        "score": {"count": 1, "percentage": 25.0},
        "group": {"count": 1, "percentage": 25.0},
    }
    assert profile["duplicate_rows"] == {"count": 1, "percentage": 25.0}
    pd.testing.assert_frame_equal(data, original)


def test_profile_includes_numeric_and_categorical_summaries():
    data = pd.DataFrame(
        {
            "amount": [10, 10, None, 40],
            "segment": ["A", "A", "B", None],
        }
    )

    profile = profile_dataset(data)

    assert profile["data_types"]["amount"] == "float64"
    assert profile["data_types"]["segment"] == str(data["segment"].dtype)
    assert pd.api.types.is_string_dtype(data["segment"].dtype)
    assert profile["unique_values"] == {"amount": 2, "segment": 2}
    assert profile["numerical_summaries"]["amount"] == {
        "count": 3,
        "mean": 20.0,
        "median": 10.0,
        "standard_deviation": pytest.approx(17.3205080757),
        "minimum": 10.0,
        "maximum": 40.0,
    }
    assert profile["categorical_summaries"]["segment"] == [
        {"value": "A", "frequency": 2, "percentage": pytest.approx(66.6666666667)},
        {"value": "B", "frequency": 1, "percentage": pytest.approx(33.3333333333)},
    ]


def test_quality_score_uses_documented_weights():
    data = pd.DataFrame(
        {
            "left": ["a", "a", None, None],
            "right": [1, 1, None, None],
        }
    )

    profile = profile_dataset(data)

    # Half the cells are missing (35 points) and half the rows repeat (15 points).
    assert profile["quality_score"] == 50.0
    assert profile["quality_score_rules"]["missing_cells_weight"] == 70
    assert profile["quality_score_rules"]["duplicate_rows_weight"] == 30


def test_empty_and_all_missing_data_are_handled_without_invalid_statistics():
    empty = profile_dataset(pd.DataFrame(columns=["number", "label"]))
    all_missing = profile_dataset(
        pd.DataFrame(
            {
                "number": pd.Series([float("nan"), float("nan")], dtype="float64"),
                "label": [None, None],
            }
        )
    )

    assert empty["rows"] == 0
    assert empty["columns"] == 2
    assert empty["quality_score"] is None
    assert empty["missing_values"]["number"] == {"count": 0, "percentage": 0.0}
    # 100% missing cells costs 70 points; one repeated row of two costs 15.
    assert all_missing["quality_score"] == 15.0
    assert all_missing["numerical_summaries"]["number"] == {
        "count": 0,
        "mean": None,
        "median": None,
        "standard_deviation": None,
        "minimum": None,
        "maximum": None,
    }
    assert all_missing["categorical_summaries"]["label"] == []


def test_mixed_values_are_profiled_without_sorting_incompatible_types():
    profile = profile_dataset(pd.DataFrame({"mixed": [1, "one", 1, None]}))

    assert profile["unique_values"]["mixed"] == 2
    assert profile["categorical_summaries"]["mixed"] == [
        {"value": 1, "frequency": 2, "percentage": pytest.approx(66.6666666667)},
        {"value": "one", "frequency": 1, "percentage": pytest.approx(33.3333333333)},
    ]
