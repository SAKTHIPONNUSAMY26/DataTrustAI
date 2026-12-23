from io import BytesIO

import pandas as pd
import pytest

from src.file_loader import UnsupportedFileTypeError, excel_sheet_names, load_uploaded_file


class NamedBytesIO(BytesIO):
    def __init__(self, payload=b"", name="upload.xlsx"):
        super().__init__(payload)
        self.name = name


def _workbook_bytes():
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame({"value": [1, 2]}).to_excel(writer, sheet_name="First", index=False)
        pd.DataFrame({"label": ["a", "b"]}).to_excel(writer, sheet_name="Second", index=False)
        pd.DataFrame().to_excel(writer, sheet_name="Empty", index=False)
    return buffer.getvalue()


def test_excel_sheet_listing_and_selected_sheet_loading():
    uploaded = NamedBytesIO(_workbook_bytes())

    assert excel_sheet_names(uploaded) == ["First", "Second", "Empty"]
    second = load_uploaded_file(uploaded, sheet_name="Second")
    assert second.to_dict(orient="list") == {"label": ["a", "b"]}


def test_excel_default_and_empty_sheet_load():
    uploaded = NamedBytesIO(_workbook_bytes())

    assert load_uploaded_file(uploaded)["value"].tolist() == [1, 2]
    empty = load_uploaded_file(uploaded, sheet_name="Empty")
    assert empty.empty


def test_csv_loading_is_preserved():
    uploaded = NamedBytesIO(b"x,y\n1,a\n", name="data.csv")

    result = load_uploaded_file(uploaded)

    assert result.to_dict(orient="records") == [{"x": 1, "y": "a"}]


def test_unsupported_extensions_and_sheet_mismatch_are_rejected():
    with pytest.raises(UnsupportedFileTypeError):
        load_uploaded_file(NamedBytesIO(b"x", name="bad.txt"))
    with pytest.raises(UnsupportedFileTypeError):
        excel_sheet_names(NamedBytesIO(b"x", name="data.csv"))
    with pytest.raises(ValueError, match="sheet_name"):
        load_uploaded_file(NamedBytesIO(b"x\n1\n", name="data.csv"), sheet_name="Sheet1")
    with pytest.raises(ValueError, match="not found"):
        load_uploaded_file(NamedBytesIO(_workbook_bytes()), sheet_name="missing")


def test_invalid_excel_file_fails_cleanly():
    with pytest.raises(Exception):
        excel_sheet_names(NamedBytesIO(b"not an excel workbook", name="broken.xlsx"))
