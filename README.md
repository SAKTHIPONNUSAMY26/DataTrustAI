# DataTrust AI

DataTrust AI is a local-first Streamlit application for profiling CSV and Excel files, detecting unusual numerical patterns, and reviewing transparent data-quality recommendations. It combines Pandas analysis with Scikit-learn Isolation Forest; it does not send data to an external AI service.

## Problem statement

CSV datasets can contain missing values, duplicate rows, inconsistent representations, invalid numeric values, and unusual records. These issues can undermine analysis and machine-learning workflows. DataTrust AI provides a repeatable way to inspect those issues, understand a weighted trust score, and preview cautious cleaning actions before downloading a separate cleaned file.

## Key features

- **Profiling:** dimensions, missingness, duplicates, types, unique values, numerical summaries, categorical frequencies, and a basic quality heuristic.
- **Anomaly detection:** Isolation Forest on numerical columns, with a configurable contamination setting, labels, and scores. An anomaly is an unusual pattern, not proof of an incorrect record.
- **Data Trust Score:** completeness (30%), validity (25%), consistency (20%), uniqueness (15%), and anomaly-free (10%), with dimension explanations.
- **Explainability:** detected issue counts, issue-heavy columns, numerical context for flagged rows, and severity-prioritized recommendations.
- **Cleaning preview:** optional numeric mean/median imputation, categorical mode imputation, infinity replacement, duplicate removal, and whitespace trimming. Changes apply to a copy; anomalous rows are not removed.
- **CSV export:** download the reviewed cleaned copy without overwriting the uploaded file.
- **Excel workbooks:** upload `.xlsx` or `.xls` files and select a worksheet when a workbook contains multiple sheets.
- **PDF report:** download a multi-page report with dataset metrics, trust dimensions, anomaly results, issue explanations, recommendations, and (from the Cleaning view) before/after comparison.
- **Dashboard:** sidebar views for Overview, Data profile, Anomalies, Trust & insights, and Cleaning.

## Technology stack

- Python 3.13 (local development environment)
- Streamlit for the interactive dashboard
- Pandas and NumPy for tabular analysis
- Scikit-learn Isolation Forest for anomaly detection
- ReportLab for PDF report generation; OpenPyXL and xlrd for `.xlsx` and `.xls` reading
- Pytest for automated checks

## Architecture and workflow

```text
CSV or Excel upload (worksheet selectable)
   |
   +--> src/profiler.py ------------> profile metrics
   +--> src/anomaly_detection.py ---> anomaly labels and scores
   +--> src/trust_score.py ---------> weighted five-dimension score
   +--> src/explainability.py ------> explanations and recommendations
   +--> src/data_cleaner.py --------> proposed cleaned copy and change report
   +--> src/report_generator.py ---> downloadable PDF report
                                      |
                                      +--> before/after comparison and CSV download

app.py connects these modules and presents the results in Streamlit.
```

The trust score and anomaly outputs are heuristics for review. Validity and consistency checks use general rules and may not capture domain-specific requirements. See the dashboard's methodology details before acting on a finding.

## Project structure

```text
app.py
requirements.txt
data/
  sample_dataset.csv
src/
  anomaly_detection.py
  data_cleaner.py
  explainability.py
  profiler.py
  trust_score.py
tests/
  test_anomaly_detection.py
  test_data_cleaner.py
  test_explainability.py
  test_profiler.py
  test_trust_score.py
```

The older `anomaly_detector.py` and `duplicate_detector.py` modules are retained as placeholders for compatibility and future work.

## Installation

Python 3.13 is used by the current local environment. From the repository root, create and activate a virtual environment if you do not already have one.

### Windows PowerShell

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### macOS or Linux

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the application

From the repository root:

```bash
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, upload a CSV or `.xlsx`/`.xls` workbook in the sidebar, select a worksheet when prompted, and navigate between dashboard sections. `data/sample_dataset.csv` is a small synthetic demonstration file; it has intentionally seeded missing values, a duplicate row, and an unusual spend value to exercise the dashboard. It contains no names, contact details, or real customer identifiers.

## Screenshots

Screenshots are not included yet. After starting the app with the sample file, capture these views and save the images under `docs/screenshots/`:

- `overview.png` — overview metrics, trust dimensions, and anomaly distribution.
- `profile.png` — column profile and missingness chart.
- `insights.png` — trust explanations and prioritized recommendations.
- `cleaning.png` — before/after comparison and proposed cleaned data.
- `report.png` — PDF report download control or a locally opened report page (redact data values before sharing).

Example Markdown to enable after adding an image:

```markdown
![DataTrust AI overview](docs/screenshots/overview.png)
```

## Streamlit Community Cloud deployment

Deployment has not been performed. To deploy after pushing the repository to GitHub:

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and connect the GitHub account that can access the repository.
2. Choose **Create app**, then select the GitHub repository and branch.
3. Set the app file path to `app.py` and choose a supported Python version compatible with the local setup (3.13 is used here).
4. Deploy and wait for dependency installation. The root `requirements.txt` is used to install dependencies.
5. Open the generated `streamlit.app` URL and verify upload, profiling, anomaly, trust, recommendation, and cleaning flows.

This app requires no secrets or API keys. Do not put private CSV files or credentials in the public repository. If secrets are added in future, configure them through the Community Cloud app settings and keep local secrets out of Git.

See the official [Community Cloud deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), [dependency guidance](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies), and [file organization guidance](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization).

## Run tests

Install the dependencies first, then run from the repository root:

```bash
python -m pytest -q
```

The tests cover profiling, anomaly detection, trust scoring, cleaning, explainability, report generation, Excel sheet selection, and edge cases. To check syntax:

```bash
python -m py_compile app.py src/anomaly_detection.py src/data_cleaner.py src/explainability.py src/file_loader.py src/profiler.py src/report_generator.py src/trust_score.py
```

## Future enhancements

- Add configurable, domain-specific validation rules and data contracts.
- Add richer report filtering and optional redacted output formats.
- Add richer time-series and multivariate visualizations where useful.
- Add dataset sampling or file-size guidance for large uploads.
- Add dedicated duplicate detection and user-reviewed anomaly workflows.
- Add dashboard screenshots and a hosted demo after deployment.
