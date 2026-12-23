"""Generate a multi-page PDF data quality report in memory."""

from __future__ import annotations

from datetime import date
from html import escape
from io import BytesIO
from typing import Any, Mapping

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.anomaly_detection import LABEL_COLUMN, SCORE_COLUMN, anomaly_summary


_DIMENSION_LABELS = {
    "completeness": "Completeness",
    "validity": "Validity",
    "consistency": "Consistency",
    "uniqueness": "Uniqueness",
    "anomaly_free": "Anomaly-free",
}


def _paragraph(value: Any, style: ParagraphStyle) -> Paragraph:
    text = "Not provided" if value is None else str(value)
    return Paragraph(escape(text).replace("\n", "<br/>"), style)


def _table(rows: list[list[Any]], widths: list[float], header: bool = True) -> Table:
    table = Table(rows, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT", splitByRow=1)
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D7DEE8")),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("ROWBACKGROUNDS", (0, 1 if header else 0), (-1, -1), [colors.white, colors.HexColor("#F5F8FC")]),
    ]
    if header:
        commands.extend([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ])
    table.setStyle(TableStyle(commands))
    return table


def _page_footer(canvas: Any, document: Any) -> None:
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D7DEE8"))
    canvas.line(18 * mm, 15 * mm, A4[0] - 18 * mm, 15 * mm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#536273"))
    canvas.drawString(18 * mm, 10 * mm, "DataTrust AI - Data quality report")
    canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {document.page}")
    canvas.restoreState()


def generate_pdf_report(
    dataset_name: str,
    data: pd.DataFrame,
    *,
    profile: Mapping[str, Any] | None = None,
    trust_score: Mapping[str, Any] | None = None,
    anomaly_results: pd.DataFrame | None = None,
    explanations: Mapping[str, Any] | None = None,
    cleaning_comparison: Mapping[str, Any] | None = None,
    report_date: date | None = None,
) -> bytes:
    """Return a PDF containing supplied analysis only, without raw dataset rows."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if not isinstance(dataset_name, str) or not dataset_name.strip():
        raise ValueError("dataset_name must be a non-empty string")

    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=22 * mm,
        title=f"DataTrust AI Report - {dataset_name}",
        author="DataTrust AI",
        subject="Dataset quality and trust analysis",
    )
    base = getSampleStyleSheet()
    title_style = ParagraphStyle("ReportTitle", parent=base["Title"], fontName="Helvetica-Bold", fontSize=22, leading=27, textColor=colors.HexColor("#17365D"), alignment=TA_CENTER, spaceAfter=6)
    subtitle_style = ParagraphStyle("ReportSubtitle", parent=base["Normal"], fontSize=9, leading=13, textColor=colors.HexColor("#536273"), alignment=TA_CENTER)
    heading_style = ParagraphStyle("SectionHeading", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=13, leading=17, textColor=colors.HexColor("#17365D"), spaceBefore=13, spaceAfter=7, keepWithNext=True)
    body_style = ParagraphStyle("ReportBody", parent=base["BodyText"], fontSize=9, leading=13, textColor=colors.HexColor("#243447"))
    cell_style = ParagraphStyle("TableCell", parent=body_style, fontSize=8, leading=10)
    header_style = ParagraphStyle("TableHeader", parent=cell_style, textColor=colors.white, fontName="Helvetica-Bold")

    def cell(value: Any, header: bool = False) -> Paragraph:
        return _paragraph(value, header_style if header else cell_style)

    story: list[Any] = [
        Spacer(1, 12 * mm),
        _paragraph("DataTrust AI", title_style),
        _paragraph("Dataset quality and trust report", subtitle_style),
        Spacer(1, 5 * mm),
        HRFlowable(width="100%", thickness=1.2, color=colors.HexColor("#3B82A0")),
        Spacer(1, 5 * mm),
        _paragraph(f"Report date: {(report_date or date.today()).isoformat()}", body_style),
        _paragraph(f"Uploaded dataset: {dataset_name}", body_style),
        Spacer(1, 2 * mm),
        _paragraph("Dataset overview", heading_style),
    ]

    missing_count = profile.get("total_missing_values") if profile else int(data.isna().sum().sum())
    duplicate_count = profile.get("duplicate_rows", {}).get("count") if profile else (int(data.duplicated().sum()) if len(data) and len(data.columns) else 0)
    overview_rows = [
        [cell("Metric", True), cell("Result", True)],
        [cell("Rows"), cell(f"{len(data):,}")],
        [cell("Columns"), cell(f"{len(data.columns):,}")],
        [cell("Missing cells"), cell(f"{missing_count:,}")],
        [cell("Duplicate records"), cell(f"{duplicate_count:,}")],
    ]
    story.append(_table(overview_rows, [70 * mm, 95 * mm]))

    story.append(_paragraph("Overall Data Trust Score", heading_style))
    overall = trust_score.get("overall_score") if trust_score else None
    story.append(_paragraph(f"{float(overall):.2f} / 100" if overall is not None else "Not provided", body_style))
    story.append(_paragraph("Trust dimensions", heading_style))
    dimension_rows = [[cell("Dimension", True), cell("Score", True), cell("Weight", True)]]
    dimensions = trust_score.get("dimensions", {}) if trust_score else {}
    weights = trust_score.get("weights", {}) if trust_score else {}
    for key, label in _DIMENSION_LABELS.items():
        score = dimensions.get(key)
        weight = weights.get(key)
        dimension_rows.append([
            cell(label),
            cell(f"{float(score):.2f} / 100" if score is not None else "Not provided"),
            cell(f"{float(weight) * 100:.1f}%" if weight is not None else "Not provided"),
        ])
    story.append(_table(dimension_rows, [65 * mm, 55 * mm, 45 * mm]))

    story.append(_paragraph("Anomaly summary", heading_style))
    if anomaly_results is not None and LABEL_COLUMN in anomaly_results.columns:
        summary = anomaly_summary(anomaly_results)
        anomaly_rows = [
            [cell("Metric", True), cell("Result", True)],
            [cell("Records analysed"), cell(f'{summary["total_records"]:,}')],
            [cell("Normal records"), cell(f'{summary["normal_records"]:,}')],
            [cell("Flagged as unusual"), cell(f'{summary["anomaly_count"]:,}')],
            [cell("Anomaly rate"), cell(f'{summary["anomaly_percentage"]:.2f}%')],
        ]
        story.append(_table(anomaly_rows, [70 * mm, 95 * mm]))
    else:
        story.append(_paragraph("Anomaly analysis was not provided.", body_style))

    story.append(_paragraph("Important column-level issues", heading_style))
    column_issues = explanations.get("columns_by_issues", []) if explanations else []
    if column_issues:
        issue_rows = [[cell("Column", True), cell("Issue count", True), cell("Detected issue details", True)]]
        for issue in column_issues[:20]:
            detail_parts = []
            for key in ("missing", "infinite", "padded_strings", "numeric_parse_failures", "mixed_types", "rows_participating_in_duplicates"):
                value = issue.get(key)
                if value:
                    detail_parts.append(f"{key.replace('_', ' ')}: {value}")
            issue_rows.append([cell(issue.get("column", "")), cell(issue.get("issue_count", 0)), cell(", ".join(detail_parts) or "No issue detail provided")])
        story.append(_table(issue_rows, [42 * mm, 24 * mm, 99 * mm]))
    else:
        story.append(_paragraph("Column-level findings were not provided.", body_style))

    story.append(_paragraph("Explainable findings", heading_style))
    if explanations:
        overall_finding = explanations.get("overall_explanation")
        if overall_finding:
            story.append(_paragraph(overall_finding, body_style))
        for dimension, reason in explanations.get("dimension_reasons", {}).items():
            story.append(_paragraph(f"{dimension.replace('_', ' ').title()}: {reason}", body_style))
        anomalies = explanations.get("anomaly_explanations", [])
        if anomalies:
            story.append(Spacer(1, 2 * mm))
            story.append(_paragraph("Anomaly context is a review signal, not proof of an error.", body_style))
            anomaly_detail_rows = [[cell("Row position", True), cell("Score", True), cell("Numerical context", True)]]
            for item in anomalies[:30]:
                contexts = item.get("numerical_context", [])
                context_text = "; ".join(
                    f'{part.get("column")}: scaled deviation {part.get("robust_deviation")}'
                    for part in contexts
                ) or "No numerical context available"
                anomaly_detail_rows.append([cell(item.get("row_position")), cell(item.get("anomaly_score")), cell(context_text)])
            story.append(_table(anomaly_detail_rows, [25 * mm, 25 * mm, 115 * mm]))
    else:
        story.append(_paragraph("Explainability findings were not provided.", body_style))

    story.append(_paragraph("Prioritized recommendations", heading_style))
    recommendations = explanations.get("recommendations", []) if explanations else []
    if recommendations:
        recommendation_rows = [[cell("Priority", True), cell("Issue and recommended action", True)]]
        for recommendation in recommendations[:50]:
            content = f'{recommendation.get("issue", "")} {recommendation.get("action", "")}'
            recommendation_rows.append([cell(str(recommendation.get("severity", "Review")).title()), cell(content)])
        story.append(_table(recommendation_rows, [27 * mm, 138 * mm]))
    else:
        story.append(_paragraph("No recommendations were provided.", body_style))

    if cleaning_comparison:
        story.append(_paragraph("Before-and-after cleaning comparison", heading_style))
        before_profile = cleaning_comparison.get("before_profile", {})
        after_profile = cleaning_comparison.get("after_profile", {})
        before_trust = cleaning_comparison.get("before_trust", {})
        after_trust = cleaning_comparison.get("after_trust", {})
        compare_rows = [[cell("Metric", True), cell("Before", True), cell("Proposed cleaned copy", True)]]
        compare_rows.extend([
            [cell("Rows"), cell(before_profile.get("rows", "Not provided")), cell(after_profile.get("rows", "Not provided"))],
            [cell("Missing cells"), cell(before_profile.get("total_missing_values", "Not provided")), cell(after_profile.get("total_missing_values", "Not provided"))],
            [cell("Duplicate rows"), cell(before_profile.get("duplicate_rows", {}).get("count", "Not provided")), cell(after_profile.get("duplicate_rows", {}).get("count", "Not provided"))],
            [cell("Profiler quality score"), cell(before_profile.get("quality_score", "Not provided")), cell(after_profile.get("quality_score", "Not provided"))],
            [cell("Data Trust Score"), cell(before_trust.get("overall_score", "Not provided")), cell(after_trust.get("overall_score", "Not provided"))],
        ])
        story.append(_table(compare_rows, [55 * mm, 50 * mm, 60 * mm]))
        changes = cleaning_comparison.get("changes")
        if changes is not None:
            story.append(Spacer(1, 2 * mm))
            story.append(_paragraph(f"Proposed cleaning change summary: {changes}", body_style))

    document.build(story, onFirstPage=_page_footer, onLaterPages=_page_footer)
    return buffer.getvalue()
