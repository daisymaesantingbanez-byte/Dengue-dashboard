# Dengue Case Forecasting and Early Warning Dashboard for Talacogon

Streamlit dashboard: weekly dengue forecasting with rainfall (SARIMAX, Holt-Winters, seasonal naive),
endemic-channel alerts, Isolation Forest, priority barangays, and downloadable reports.

The 16 barangay names and their population shares come from the PSA list (2020 census); the case counts are made up.
**All case data in this repo is SYNTHETIC (4,928 rows x 28 columns), not real Municipal Health Office records.**
The output is a planning aid, not an official outbreak declaration.

## Pages (same as the six figures in the proposal, Section 7)
1. Data Exploration
2. Data Mining Analysis (rainfall lag, forecast, model comparison, endemic channel, alert evaluation)
3. Interactive Visualization (heatmap, drill-down, comparisons)
4. Interpretation and Insights
5. Decision Support (alert level, expected cases, actions, priority barangays)
6. Reporting (Excel, PDF, CSV)

## Unique feature (page 5): Rain Countdown + What-If Response Planner
- **Rain Countdown:** finds the last heavy-rain week and counts down to the usual rise window
  (using the lag found in the data). It also shows how often past heavy-rain episodes were really followed by a rise.
- **What-If Planner:** the user sets extra clean-up drives and fogging and assumed effects; the dashboard shows
  expected cases and hospital stays avoided. The effects are assumptions, not measured results.

## Files
| File | Use |
| --- | --- |
| app.py | The dashboard (run this) |
| common.py | Data loading, models, alerts, unique feature, reports |
| rules.py | Alert levels and recommended actions |
| generate_data.py | Makes the synthetic CSV |
| dengue_talacogon.csv | The dataset (28 columns) |
| requirements.txt | Python packages |

## Run on your computer
```
pip install -r requirements.txt
streamlit run app.py
```

## Use real data
Replace `dengue_talacogon.csv` with aggregated weekly data (one row per barangay per week) using the same 28 column names.
Keep: year (ISO year), epi_week (ISO week), month, barangay, suspected_cases, rainfall_mm, population and the other columns.
No names or addresses. Only counts (RA 10173).

## Deploy
Push all files to GitHub (main branch), then on share.streamlit.io choose the repo and `app.py`.
