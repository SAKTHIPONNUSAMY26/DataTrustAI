from datetime import date
import base64
import re
import zlib

import pandas as pd
import pytest

from src.anomaly_detection import detect_anomalies
from src.explainability import explain_data_quality
from src.profiler import profile_dataset
from src.report_generator import generate_pdf_report
from src.trust_score import calculate_trust_score


def _pdf_text_content(pdf):
    pieces = [pdf]
    for match in re.finditer(rb"stream\r?\n(.*?)endstream", pdf, re.DOTALL):
        encoded = match.group(1)
        try:
            decoded = base64.a85decode(encoded, adobe=True)
            pieces.append(zlib.decompress(decoded))
            continue
        except (ValueError, zlib.error):
            pass
        try:
            pieces.append(zlib.decompress(encoded))
        except zlib.error:
            pass
    return b"\n".join(pieces)


def _analysis(data):
    profile = profile_dataset(data)
    anomalies = detect_anomalies(data)
    trust = calculate_trust_score(data, profile=profile, anomaly_results=anomalies)
    explanations = explain_data_quality(data, trust, anomalies)
    return profile, anomalies, trust, explanations


def test_generates_valid_pdf_with_analysis_sections_and_date():
    data = pd.DataFrame({"amount": [1, 2, None, 1000], "group": ["A", "A", "B", "C"]})
    profile, anomalies, trust, explanations = _analysis(data)

    pdf = generate_pdf_report(
        "demo.csv", data, profile=profile, trust_score=trust,
        anomaly_results=anomalies, explanations=explanations,
        report_date=date(2026, 12, 23),
    )

    assert pdf.startswith(b"%PDF-")
    assert b"%%EOF" in pdf[-2048:]
    assert b"/Count" in pdf
    assert b"demo.csv" in _pdf_text_content(pdf)


def test_empty_dataset_generates_report_without_analysis_data():
    pdf = generate_pdf_report("empty.xlsx", pd.DataFrame())

    assert pdf.startswith(b"%PDF-")
    assert b"Not provided" in _pdf_text_content(pdf)
    assert b"%%EOF" in pdf[-2048:]


def test_missing_optional_sections_are_marked_not_invented():
    data = pd.DataFrame({"x": [1, 2]})
    pdf = generate_pdf_report("minimal.csv", data, profile=profile_dataset(data))

    assert pdf.startswith(b"%PDF-")
    pdf_text = _pdf_text_content(pdf)
    assert b"Anomaly analysis was not provided" in pdf_text
    assert b"Explainability findings were not provided" in pdf_text


def test_cleaning_comparison_is_included_when_supplied():
    before = pd.DataFrame({"x": [1, None, 3]})
    after = before.fillna(2)
    before_profile, _, before_trust, _ = _analysis(before)
    after_profile, _, after_trust, _ = _analysis(after)
    comparison = {
        "before_profile": before_profile,
        "after_profile": after_profile,
        "before_trust": before_trust,
        "after_trust": after_trust,
        "changes": {"missing_filled_by_column": {"x": 1}},
    }
    pdf = generate_pdf_report("cleaning.csv", before, cleaning_comparison=comparison)

    assert b"Before-and-after cleaning comparison" in _pdf_text_content(pdf)


def test_long_recommendation_table_spans_multiple_pages_and_omits_raw_rows():
    private_value = 987654321
    data = pd.DataFrame({"amount": [1, 2, private_value]})
    explanations = {
        "columns_by_issues": [],
        "dimension_reasons": {},
        "anomaly_explanations": [],
        "recommendations": [
            {"severity": "medium", "issue": f"Issue {index}", "action": "Review this long but useful action. " * 8}
            for index in range(60)
        ],
    }
    pdf = generate_pdf_report("private.csv", data, explanations=explanations)
    page_count = len(re.findall(rb"/Type\s*/Page\b", pdf))

    assert page_count > 1
    assert str(private_value).encode() not in _pdf_text_content(pdf)


@pytest.mark.parametrize("dataset_name", ["", "   ", None])
def test_invalid_dataset_names_are_rejected(dataset_name):
    with pytest.raises(ValueError):
        generate_pdf_report(dataset_name, pd.DataFrame())
