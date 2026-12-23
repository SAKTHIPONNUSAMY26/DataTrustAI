"""Professional Streamlit dashboard for DataTrust AI."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from pathlib import Path

from src.anomaly_detection import LABEL_COLUMN, SCORE_COLUMN, anomaly_summary, detect_anomalies
from src.data_cleaner import clean_dataset, inspect_data
from src.explainability import explain_data_quality
from src.profiler import profile_dataset
from src.trust_score import calculate_trust_score
from src.file_loader import excel_sheet_names, load_uploaded_file
from src.report_generator import generate_pdf_report


st.set_page_config(page_title="DataTrust AI", page_icon="🔎", layout="wide")

with st.sidebar:
    st.title("DataTrust AI")
    st.caption("Dataset quality workspace")
    page = st.radio(
        "Navigate",
        ["Overview", "Data profile", "Anomalies", "Trust & insights", "Cleaning"],
        label_visibility="collapsed",
    )
    uploaded_file = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx", "xls"])
    contamination = st.slider(
        "Anomaly sensitivity",
        min_value=0.01,
        max_value=0.50,
        value=0.05,
        step=0.01,
        help="Expected proportion of records Isolation Forest may label as unusual.",
    )
    st.caption("An anomaly is an unusual pattern, not necessarily an incorrect record.")

st.title(page)
st.caption("Profile, assess, and review data quality with transparent rules and model outputs.")

if uploaded_file is None:
    st.info("Upload a CSV or Excel workbook from the sidebar to begin. A sample file is available at `data/sample_dataset.csv`.")
    st.stop()

upload_extension = Path(uploaded_file.name).suffix.lower()
sheet_name = None
if upload_extension in {".xlsx", ".xls"}:
    try:
        sheets = excel_sheet_names(uploaded_file)
        if not sheets:
            st.error("This Excel workbook contains no worksheets.")
            st.stop()
        sheet_name = st.sidebar.selectbox("Excel worksheet", sheets)
    except Exception as error:
        st.error(f"Could not inspect this Excel workbook: {error}")
        st.stop()

try:
    data = load_uploaded_file(uploaded_file, sheet_name=sheet_name)
except Exception as error:
    st.error(f"Could not read this uploaded file: {error}")
    st.stop()

dataset_name = Path(uploaded_file.name).name
if sheet_name is not None:
    dataset_name = f"{dataset_name} · {sheet_name}"
if data.empty:
    st.info("The selected file or worksheet is empty. The report and dashboard will show available zero-row metrics.")

profile = profile_dataset(data)
anomaly_results = detect_anomalies(data, contamination=contamination)
anomaly_stats = anomaly_summary(anomaly_results)
trust = calculate_trust_score(data, profile=profile, anomaly_results=anomaly_results)
explanations = explain_data_quality(data, trust, anomaly_results)


def show_overview_metrics() -> None:
    score = trust["overall_score"]
    cols = st.columns(5)
    cols[0].metric("Rows", f'{profile["rows"]:,}')
    cols[1].metric("Columns", f'{profile["columns"]:,}')
    cols[2].metric("Missing cells", f'{profile["total_missing_values"]:,}')
    cols[3].metric("Duplicate rows", f'{profile["duplicate_rows"]["count"]:,}')
    cols[4].metric("Anomalies", f'{anomaly_stats["anomaly_count"]:,}')
    st.metric("Overall Data Trust Score", f"{score:.1f}/100", "High" if score >= 80 else "Moderate" if score >= 50 else "Needs review")
    st.progress(int(score), text="Weighted score across five data quality dimensions")


cleaning_comparison = None

if page == "Overview":
    show_overview_metrics()
    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Trust dimensions")
        dimension_names = {
            "completeness": "Completeness", "validity": "Validity",
            "consistency": "Consistency", "uniqueness": "Uniqueness",
            "anomaly_free": "Anomaly-free",
        }
        dimension_table = pd.DataFrame([
            {"Dimension": dimension_names[key], "Score": value, "Weight": f'{trust["weights"][key] * 100:.0f}%'}
            for key, value in trust["dimensions"].items()
        ])
        st.bar_chart(dimension_table, x="Dimension", y="Score")
        st.dataframe(dimension_table, hide_index=True, use_container_width=True)
    with right:
        st.subheader("Record classification")
        distribution = pd.DataFrame({
            "Classification": ["Normal", "Anomaly"],
            "Records": [anomaly_stats["normal_records"], anomaly_stats["anomaly_count"]],
        })
        st.bar_chart(distribution, x="Classification", y="Records")
        st.caption(f'{anomaly_stats["anomaly_percentage"]:.1f}% of records were flagged at {contamination:.0%} contamination.')
    st.subheader("Data preview")
    st.caption(f"Showing the first {min(100, len(data)):,} of {len(data):,} rows and all {len(data.columns):,} columns.")
    st.dataframe(data.head(100), hide_index=True, use_container_width=True)

elif page == "Data profile":
    st.subheader("Dataset quality")
    summary_cols = st.columns(4)
    summary_cols[0].metric("Rows", f'{profile["rows"]:,}')
    summary_cols[1].metric("Columns", f'{profile["columns"]:,}')
    summary_cols[2].metric("Missing cells", f'{profile["total_missing_values"]:,}')
    summary_cols[3].metric("Duplicate rows", f'{profile["duplicate_rows"]["count"]:,}', f'{profile["duplicate_rows"]["percentage"]:.1f}%')
    st.subheader("Column summary")
    if data.columns.size:
        column_table = pd.DataFrame([
            {
                "Column": column,
                "Type": profile["data_types"][column],
                "Non-missing": int(data[column].notna().sum()),
                "Missing": profile["missing_values"][column]["count"],
                "Missing (%)": profile["missing_values"][column]["percentage"],
                "Unique": profile["unique_values"][column],
            }
            for column in data.columns
        ])
        st.dataframe(column_table, hide_index=True, use_container_width=True)
        missing_chart = column_table[["Column", "Missing (%)"]].sort_values("Missing (%)", ascending=False)
        st.subheader("Missingness by column")
        st.bar_chart(missing_chart, x="Column", y="Missing (%)")
        selected = st.selectbox("Explore a column", list(data.columns))
        if selected in profile["numerical_summaries"]:
            st.markdown("**Numerical statistics**")
            st.dataframe(pd.DataFrame([profile["numerical_summaries"][selected]]), hide_index=True, use_container_width=True)
            values = pd.to_numeric(data[selected], errors="coerce").replace([float("inf"), float("-inf")], pd.NA).dropna()
            if not values.empty:
                bins = pd.cut(values, bins=min(20, max(1, int(values.nunique()))), duplicates="drop")
                chart = bins.value_counts(sort=False).rename("Rows").to_frame()
                chart.index = chart.index.astype(str)
                st.bar_chart(chart)
        else:
            values = profile["categorical_summaries"][selected]
            if values:
                category_table = pd.DataFrame(values)
                category_table["value"] = category_table["value"].astype(str)
                st.bar_chart(category_table, x="value", y="frequency")
                st.dataframe(category_table, hide_index=True, use_container_width=True)
            else:
                st.info("No non-missing values are available for this column.")
    else:
        st.info("This dataset has no columns to profile.")
    with st.expander("Profiler quality score methodology"):
        st.write(profile["quality_score_rules"]["description"])

elif page == "Anomalies":
    st.write("Isolation Forest reviews numerical columns. A flag means the record is unusual in this dataset; it does not prove the record is wrong.")
    cols = st.columns(4)
    cols[0].metric("Records analysed", f'{anomaly_stats["total_records"]:,}')
    cols[1].metric("Normal", f'{anomaly_stats["normal_records"]:,}')
    cols[2].metric("Anomalies", f'{anomaly_stats["anomaly_count"]:,}')
    cols[3].metric("Anomaly rate", f'{anomaly_stats["anomaly_percentage"]:.1f}%')
    st.caption("Numerical columns: " + (", ".join(map(str, profile["numerical_summaries"])) or "none"))
    distribution = pd.DataFrame({
        "Classification": ["Normal", "Anomaly"],
        "Records": [anomaly_stats["normal_records"], anomaly_stats["anomaly_count"]],
    })
    st.subheader("Normal vs anomaly distribution")
    st.bar_chart(distribution, x="Classification", y="Records")
    flagged = anomaly_results.loc[anomaly_results[LABEL_COLUMN] == "Anomaly"]
    st.subheader("Flagged records")
    if flagged.empty:
        st.info("No records were flagged with the current sensitivity, or no usable numeric features were available.")
    else:
        st.caption("Lower Isolation Forest decision scores indicate more unusual records.")
        st.dataframe(flagged.sort_values(SCORE_COLUMN), hide_index=True, use_container_width=True)
    if explanations["anomaly_explanations"]:
        st.subheader("Numerical context")
        st.dataframe(pd.DataFrame(explanations["anomaly_explanations"]), hide_index=True, use_container_width=True)

elif page == "Trust & insights":
    score_col, chart_col = st.columns([1, 2])
    with score_col:
        st.metric("Overall Data Trust Score", f'{trust["overall_score"]:.1f}/100')
        st.progress(int(trust["overall_score"]))
        st.write(explanations["overall_explanation"])
    with chart_col:
        dimensions = pd.DataFrame([
            {"Dimension": key.replace("_", " ").title(), "Score": value, "Weight (%)": trust["weights"][key] * 100}
            for key, value in trust["dimensions"].items()
        ])
        st.subheader("Five trust dimensions")
        st.bar_chart(dimensions, x="Dimension", y="Score")
        st.dataframe(dimensions, hide_index=True, use_container_width=True)
    with st.expander("Dimension explanations", expanded=True):
        for dimension, reason in explanations["dimension_reasons"].items():
            st.write(f'**{dimension.replace("_", " ").title()}:** {reason}')
    st.subheader("Columns contributing most to detected issues")
    if explanations["columns_by_issues"]:
        st.dataframe(pd.DataFrame(explanations["columns_by_issues"]).head(10), hide_index=True, use_container_width=True)
    else:
        st.success("No column-level issues matched the current rules.")
    st.subheader("Prioritized recommendations")
    recommendations = explanations["recommendations"]
    for severity in ["high", "medium", "low", "review"]:
        items = [item for item in recommendations if item["severity"] == severity]
        if items:
            with st.expander(f"{severity.title()} priority · {len(items)}", expanded=severity == "high"):
                for item in items:
                    st.markdown(f'**{item["issue"]}**  \n{item["action"]}')
                    if item["cleaning_control"]:
                        st.caption("Related control is available in the Cleaning section.")

else:  # Cleaning
    st.write("Choose proposed operations, review the result and metrics, then download a separate CSV. The uploaded dataset is never overwritten. Anomalies are not removed.")
    findings = inspect_data(data)
    cols = st.columns(4)
    cols[0].metric("Missing cells", f'{findings["missing_cells"]:,}')
    cols[1].metric("Infinite values", f'{findings["infinite_values"]:,}')
    cols[2].metric("Duplicate rows", f'{findings["duplicate_rows"]:,}')
    cols[3].metric("Padded strings", f'{findings["padded_string_values"]:,}')
    controls = st.columns(4)
    numeric_strategy = controls[0].selectbox("Numeric imputation", ["median", "mean"], help="Used for numeric missing and replaced infinite values.")
    remove_duplicates = controls[1].checkbox("Remove duplicates", value=False)
    replace_infinite = controls[2].checkbox("Replace infinities", value=True)
    trim_whitespace = controls[3].checkbox("Trim whitespace", value=True)
    cleaned, report = clean_dataset(
        data,
        numeric_strategy=numeric_strategy,
        remove_duplicates=remove_duplicates,
        replace_infinite=replace_infinite,
        trim_whitespace=trim_whitespace,
    )
    st.subheader("Proposed changes")
    st.json(report["changes"])
    before_profile, after_profile = profile_dataset(data), profile_dataset(cleaned)
    before_anomaly_results = anomaly_results
    after_anomaly_results = detect_anomalies(cleaned, contamination=contamination)
    before_trust = calculate_trust_score(data, profile=before_profile, anomaly_results=before_anomaly_results)
    after_trust = calculate_trust_score(cleaned, profile=after_profile, anomaly_results=after_anomaly_results)
    cleaning_comparison = {
        "before_profile": before_profile,
        "after_profile": after_profile,
        "before_trust": before_trust,
        "after_trust": after_trust,
        "changes": report["changes"],
    }
    before_metrics, after_metrics = st.columns(2)
    for container, label, current_profile, current_trust in [
        (before_metrics, "Before cleaning", before_profile, before_trust),
        (after_metrics, "Proposed cleaned copy", after_profile, after_trust),
    ]:
        container.subheader(label)
        container.metric("Rows", f'{current_profile["rows"]:,}', None if label == "Before cleaning" else f'{current_profile["rows"] - before_profile["rows"]:+,}')
        container.metric("Missing cells", f'{current_profile["total_missing_values"]:,}', None if label == "Before cleaning" else f'{current_profile["total_missing_values"] - before_profile["total_missing_values"]:+,}')
        container.metric("Duplicate rows", f'{current_profile["duplicate_rows"]["count"]:,}', None if label == "Before cleaning" else f'{current_profile["duplicate_rows"]["count"] - before_profile["duplicate_rows"]["count"]:+,}')
        container.metric("Profiler quality", f'{current_profile["quality_score"]:.1f}/100' if current_profile["quality_score"] is not None else "N/A")
        container.metric("Data Trust Score", f'{current_trust["overall_score"]:.1f}/100', None if label == "Before cleaning" else f'{current_trust["overall_score"] - before_trust["overall_score"]:+.1f}')
    st.subheader("Cleaned data preview")
    st.dataframe(cleaned.head(500), hide_index=True, use_container_width=True)
    if len(cleaned) > 500:
        st.caption("Showing the first 500 cleaned rows. The download includes all rows.")
    st.download_button(
        "Download cleaned CSV",
        data=cleaned.to_csv(index=False).encode("utf-8"),
        file_name="datatrust_cleaned.csv",
        mime="text/csv",
        use_container_width=True,
    )

pdf_report = generate_pdf_report(
    dataset_name,
    data,
    profile=profile,
    trust_score=trust,
    anomaly_results=anomaly_results,
    explanations=explanations,
    cleaning_comparison=cleaning_comparison,
)
st.download_button(
    "Download DataTrust AI PDF report",
    data=pdf_report,
    file_name="datatrust_report.pdf",
    mime="application/pdf",
    use_container_width=True,
)
