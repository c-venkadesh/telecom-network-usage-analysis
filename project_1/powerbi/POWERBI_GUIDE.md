# Power BI Dashboard Setup

After running `python telecom_analysis.py`, Power BI-ready tables are exported into the `powerbi/` folder.

## 1. Load Data into Power BI Desktop
1. Open Power BI Desktop -> **Get Data -> Text/CSV**.
2. Import:
   - `powerbi/fact_customer_usage.csv`
   - `powerbi/dim_plans.csv`
   - `powerbi/segment_summary.csv`
3. In **Model View**, connect `dim_plans[plan_name]` (1) -> `fact_customer_usage[current_plan]` (*).

## 2. Apply Theme & DAX Measures
1. Go to **View -> Themes -> Browse for themes** and select `powerbi/powerbi_theme.json`.
2. Create a blank table named `_Measures` and paste the formulas from `powerbi/dax_measures.dax`.

## 3. Recommended Report Pages

### Page 1: Network Usage & Segment Overview
- **KPI Cards**: `Total Subscribers`, `High Utilization Share %`, `Total Overage Revenue`, `Upgrade Candidates`, `Projected Annual Uplift`
- **Clustered Bar Chart**: `current_plan` vs. `Avg Data Utilization %` and `Avg Call Utilization %`
- **Scatter Plot**: `data_usage_pct` (X) vs. `call_usage_pct` (Y), Legend = `segment`, Size = `overage_fee`
- **Slicers**: `region`, `plan_type`, `current_plan`

### Page 2: Plan Upgrade Recommendations
- **Donut / Funnel Chart**: Count of customers by `upgrade_priority` (`High`, `Medium`, `Retain`, `Top Tier`)
- **Matrix / Action Table**: `customer_id`, `region`, `current_plan`, `segment`, `total_addons`, `overage_fee`, `upgrade_probability`, `recommended_plan`, `projected_fee_uplift` (sorted descending by `upgrade_probability`)
