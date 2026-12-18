# NSW Road Crash Severity Classification

[中文说明](README.zh-CN.md)  ·  [Portfolio case study (中文)](https://hangyi-data-portfolio.foggycinch32.chatgpt.site/#p2)

## Which severity categories are most often missed?

I merged two TfNSW releases by crash ID and excluded outcome fields such as injury counts. I tuned on 2016–2022, compared four models on 2023 and evaluated the selected Categorical Naive Bayes model on **18,939 crashes** in 2024.

Five-class Macro F1 was **0.365**. Fatal-crash recall was **18.8%** (56/298), versus 66.2% for non-casualty towaways. The model is not suitable for emergency dispatch.

![Recall by severity in 2024](assets/results.png)

[Data preparation](src/nsw_crash_severity/data.py) · [Temporal evaluation](src/nsw_crash_severity/modeling.py) · [Streamlit](app.py) · [Tests](tests/)

Chart source for this run (generated locally): `results/test_class_report.csv`

## What it does

1. Downloads the official TfNSW CRASH workbooks for 2016-2020 and 2020-2024.
2. De-duplicates overlapping Crash IDs, preferring the newer release for overlap.
3. Uses only an explicit, early-observable feature allowlist and records missingness.
4. Tunes four classifiers with five expanding annual validation folds inside 2016-2022.
5. Selects the model on 2023 and evaluates 2024 only once as a locked final test.
6. Writes reproducible reports and serves interactive EDA and evaluation views in Streamlit.

## Data and attribution

Data source: [TfNSW NSW Crash Data](https://opendata.transport.nsw.gov.au/dataset/nsw-crash-data), published by Transport for NSW and listed as [Creative Commons Attribution](https://data.nsw.gov.au/data/en/dataset/2-nsw-crash-data); check the terms of each release. The downloader saves the source URL, access time, and SHA-256 file hash in `data/raw/source_manifest.json`.

The project uses the CRASH workbooks only. Raw files, processed records, trained models, and generated results are excluded from Git.

## Reproduce locally

Use a separate Python 3.11 or 3.12 environment in the repository root. Initial data download requires network access.

```powershell
python -m pip install -e ".[dev]"
python -m nsw_crash_severity.pipeline
python -m streamlit run app.py
```

If direct download fails, save the two official CRASH workbooks (not TRAFFIC UNIT) under the names below, then run:

- `data/raw/nsw_road_crash_data_2016-2020_crash.xlsx`
- `data/raw/nsw_road_crash_data_2020-2024_crash.xlsx`

```powershell
python -m nsw_crash_severity.pipeline --skip-download
```

Run tests with:

```powershell
python -m pytest
```

## Methodology

The target has five classes: Fatal, Serious Injury, Moderate Injury, Minor/Other Injury, and Non-casualty (towaway). Models use 2016-2022 for training, 2023 for selection, and 2024 for final evaluation. The primary metric is Macro F1 with all five labels explicitly included; an unpredicted class receives F1 = 0.

The four compared models are Categorical Naive Bayes, Decision Tree, Random Forest, and Elastic-Net Logistic Regression. Injury counts, post-crash outcomes, and other outcome-style fields are deliberately excluded.

## Coursework and responsible use

This is a clean-room recreation inspired by the analytical theme and workflow of a university assignment. It does **not** contain University of Sydney course materials, assignment questions, submitted work, team contributions, code, charts, reports, notebooks, or personal information.

The analysis is for explanatory comparison only. It is not investment advice, a causal claim, an emergency dispatch system, or a substitute for trained human judgement and operational safety protocols.
