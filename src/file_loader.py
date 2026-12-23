"""CSV and Excel upload loading with workbook sheet discovery."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


class UnsupportedFileTypeError(ValueError):
    """Raised when an upload has an unsupported or missing file extension."""


def _extension(uploaded_file: Any) -> str:
    name = getattr(uploaded_file, "name", "")
    suffix = Path(str(name)).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(f"Unsupported file type: {suffix or 'no extension'}")
    return suffix


def excel_sheet_names(uploaded_file: Any) -> list[str]:
    """Return sheet names for an Excel upload, raising for non-Excel files."""
    extension = _extension(uploaded_file)
    if extension not in {".xlsx", ".xls"}:
        raise UnsupportedFileTypeError("Sheet selection is available only for .xlsx and .xls files")
    uploaded_file.seek(0)
    with pd.ExcelFile(uploaded_file) as workbook:
        return list(workbook.sheet_names)


def load_uploaded_file(uploaded_file: Any, sheet_name: str | None = None) -> pd.DataFrame:
    """Read an uploaded CSV or selected Excel sheet into a DataFrame."""
    extension = _extension(uploaded_file)
    uploaded_file.seek(0)
    if extension == ".csv":
        if sheet_name is not None:
            raise ValueError("sheet_name is only valid for Excel uploads")
        return pd.read_csv(uploaded_file)

    with pd.ExcelFile(uploaded_file) as workbook:
        if not workbook.sheet_names:
            raise ValueError("This Excel workbook contains no worksheets")
        selected_sheet = sheet_name if sheet_name is not None else workbook.sheet_names[0]
        if selected_sheet not in workbook.sheet_names:
            raise ValueError(f"Excel sheet not found: {selected_sheet}")
        return pd.read_excel(workbook, sheet_name=selected_sheet)
