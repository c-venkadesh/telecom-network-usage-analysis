# Telecom Network Usage & Plan Upgrade Recommendation Analysis

Analysis of telecom subscriber data, call traffic, and add-on usage using **Python**, **Pandas**, **Matplotlib**, and **Scikit-learn**, paired with a star-schema **Power BI** reporting layer to track high-utilization segments and targeted plan upgrades.

## Tools & Technologies
- **Python**: Pandas, NumPy, Matplotlib, Scikit-learn (`KMeans`, `StandardScaler`, `RandomForestClassifier`)
- **Power BI**: Star-schema data model (`fact_customer_usage` + `dim_plans`), DAX KPI measures, and custom report theme JSON

## Prerequisites
- Python 3.10+ (`pip install -r requirements.txt`)
- Power BI Desktop (to open and refresh the BI dashboard from `powerbi/`)

## Project Structure
- `telecom_analysis.py` — Generates subscriber usage data (`data/telecom_usage.csv`), runs EDA, segments customers with K-Means, trains a Random Forest upgrade model, and exports charts + Power BI tables
- `outputs/` — Exploratory & model charts (`usage_by_plan.png`, `addon_impact.png`, `customer_segments.png`, `feature_importance.png`) and `upgrade_recommendations.csv`
- `powerbi/` — BI-ready tables (`fact_customer_usage.csv`, `dim_plans.csv`, `segment_summary.csv`), `dax_measures.dax`, `powerbi_theme.json`, and `POWERBI_GUIDE.md`

## How to Run
```bash
pip install -r requirements.txt
python telecom_analysis.py
```

## Key Findings (1,200 Subscribers)
- **Customer Segments (`KMeans`, `k=3`)**:
  - **High-Utilization Heavy Users** (`169` customers): `135.29%` avg data usage, `124.41%` avg call usage, `$41.52` avg overage fee (`128` upgrade candidates)
  - **Steady Mainstream** (`537` customers): `88.96%` avg data usage, `85.45%` avg call usage, `$4.55` avg overage fee (`57` upgrade candidates)
  - **Low-Usage Savers** (`494` customers): `48.59%` avg data usage, `43.52%` avg call usage, `$2.08` avg overage fee (`11` upgrade candidates)
- **Upgrade Classifier (`RandomForestClassifier`)**: `86.3%` accuracy and `0.867` ROC-AUC on held-out test subscribers, flagging `161` High-priority and `35` Medium-priority upgrade targets.

## Power BI Setup
1. Open Power BI Desktop and load `powerbi/fact_customer_usage.csv`, `powerbi/dim_plans.csv`, and `powerbi/segment_summary.csv`.
2. Link `dim_plans[plan_name]` (1) -> `fact_customer_usage[current_plan]` (*) in Model View.
3. Import `powerbi/powerbi_theme.json` via **View -> Themes -> Browse for themes**.
4. Add the KPI measures from `powerbi/dax_measures.dax` (`Total Subscribers`, `High Utilization Share %`, `Total Overage Revenue`, `Upgrade Candidates`, `Projected Annual Uplift`).
5. Follow `powerbi/POWERBI_GUIDE.md` for the two-page dashboard layout.
