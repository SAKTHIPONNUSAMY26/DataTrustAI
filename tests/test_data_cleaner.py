import numpy as np
import pandas as pd
import pytest

from src.data_cleaner import clean_dataset, inspect_data


def test_numeric_mean_and_median_fill_without_mutating_original():
    data = pd.DataFrame({"x": [1.0, np.nan, 5.0, 100.0]})
    original = data.copy(deep=True)

    median_clean, median_report = clean_dataset(data, numeric_strategy="median")
    mean_clean, _ = clean_dataset(data, numeric_strategy="mean")

    assert median_clean["x"].tolist() == [1.0, 5.0, 5.0, 100.0]
    assert mean_clean["x"].tolist() == [1.0, 35.333333333333336, 5.0, 100.0]
    assert median_report["changes"]["missing_filled_by_column"] == {"x": 1}
    pd.testing.assert_frame_equal(data, original)


def test_categorical_missing_values_use_mode():
    data = pd.DataFrame({"category": ["red", "blue", "red", None]})
    cleaned, report = clean_dataset(data)

    assert cleaned["category"].tolist() == ["red", "blue", "red", "red"]
    assert report["changes"]["missing_filled_by_column"] == {"category": 1}


def test_infinite_values_are_replaced_then_imputed_safely():
    data = pd.DataFrame({"value": [2.0, np.inf, 4.0, -np.inf]})
    cleaned, report = clean_dataset(data)

    assert cleaned["value"].tolist() == [2.0, 3.0, 4.0, 3.0]
    assert report["changes"]["infinite_replaced_by_column"] == {"value": 2}
    assert report["after"]["infinite_values"] == 0


def test_duplicates_and_suspicious_whitespace_are_opt_in_or_reported():
    data = pd.DataFrame({"name": [" Ada ", "Ada", "Lin"]})
    cleaned, report = clean_dataset(data, remove_duplicates=True)

    assert len(cleaned) == 2
    assert cleaned["name"].tolist() == ["Ada", "Lin"]
    assert report["before"]["duplicate_rows"] == 0
    assert report["changes"]["whitespace_trimmed_by_column"] == {"name": 1}
    assert report["changes"]["duplicate_rows_removed"] == 1


def test_duplicates_are_kept_when_option_is_disabled():
    data = pd.DataFrame({"x": [1, 1]})
    cleaned, report = clean_dataset(data)

    assert len(cleaned) == 2
    assert report["before"]["duplicate_rows"] == 1
    assert report["changes"]["duplicate_rows_removed"] == 0


def test_all_missing_columns_and_empty_datasets_are_safe():
    all_missing = pd.DataFrame({"number": [np.nan, np.nan], "label": [None, None]})
    cleaned, report = clean_dataset(all_missing)
    empty, empty_report = clean_dataset(pd.DataFrame())

    assert cleaned.isna().all().all()
    assert report["changes"]["missing_filled_by_column"] == {}
    assert empty.empty
    assert empty_report["after"]["missing_cells"] == 0


def test_inspection_reports_issue_counts():
    info = inspect_data(pd.DataFrame({"x": [np.inf, np.nan, 1.0], "s": [" a ", "b", "b"]}))

    assert info["missing_cells"] == 1
    assert info["infinite_values"] == 1
    assert info["padded_string_values"] == 1


@pytest.mark.parametrize("bad_input", [[1, 2], "not a frame"])
def test_invalid_input_is_rejected(bad_input):
    with pytest.raises(TypeError, match="DataFrame"):
        clean_dataset(bad_input)


def test_invalid_options_and_duplicate_column_names_are_rejected():
    with pytest.raises(ValueError, match="numeric_strategy"):
        clean_dataset(pd.DataFrame({"x": [1]}), numeric_strategy="mode")
    with pytest.raises(ValueError, match="unique"):
        clean_dataset(pd.DataFrame([[1, 2]], columns=["x", "x"]))
