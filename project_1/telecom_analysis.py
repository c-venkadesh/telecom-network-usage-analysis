import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

PLANS = {
    "Basic":     {"fee": 25, "data_gb": 10,  "call_mins": 300,  "next": "Standard"},
    "Standard":  {"fee": 45, "data_gb": 30,  "call_mins": 800,  "next": "Plus"},
    "Plus":      {"fee": 65, "data_gb": 75,  "call_mins": 1800, "next": "Unlimited"},
    "Unlimited": {"fee": 85, "data_gb": 150, "call_mins": 4000, "next": None},
}
PLAN_ORDER = ["Basic", "Standard", "Plus", "Unlimited"]


def build_sample_dataset(rows=1200, seed=42):
    rng = np.random.default_rng(seed)
    plans = rng.choice(PLAN_ORDER, size=rows, p=[0.28, 0.36, 0.23, 0.13])
    regions = rng.choice(["North", "South", "East", "West"], size=rows, p=[0.27, 0.31, 0.22, 0.20])
    plan_types = rng.choice(["Prepaid", "Postpaid"], size=rows, p=[0.42, 0.58])
    data_cap = np.array([PLANS[p]["data_gb"] for p in plans])
    call_cap = np.array([PLANS[p]["call_mins"] for p in plans])
    profile = rng.choice([0, 1, 2], size=rows, p=[0.33, 0.44, 0.23])

    data_ratio = np.where(profile == 0, rng.normal(0.45, 0.14, rows), np.where(profile == 1, rng.normal(0.82, 0.16, rows), rng.normal(1.28, 0.22, rows))).clip(0.12, 2.05)
    call_ratio = np.where(profile == 0, rng.normal(0.42, 0.15, rows), np.where(profile == 1, rng.normal(0.78, 0.17, rows), rng.normal(1.18, 0.24, rows))).clip(0.10, 1.95)
    data_used = np.round(data_cap * data_ratio, 1)
    call_mins = np.round(call_cap * call_ratio).astype(int)
    intl_mins = np.round(rng.gamma(1.6, 12.0, rows) * np.where(profile == 2, 1.8, 0.7), 1)
    excess_gb, excess_calls = np.maximum(0.0, data_used - data_cap), np.maximum(0, call_mins - call_cap)
    addon_data = np.clip(np.round(excess_gb / 6.5 + rng.poisson(0.25, rows)), 0, 5).astype(int)
    addon_voice = np.clip((excess_calls > 100).astype(int) + (intl_mins > 35).astype(int), 0, 3)
    ott_addon = rng.binomial(1, np.where(profile == 2, 0.58, 0.28))

    # Unlimited covers domestic usage; only international roaming adds extra fee
    overage = np.where(plans == "Unlimited", intl_mins * 0.15,
                       np.maximum(0.0, excess_gb - addon_data * 3.0) * 4.2 + excess_calls * 0.04 + intl_mins * 0.15).round(2)
    logit = (-3.5 + 2.4 * np.maximum(0.0, data_ratio - 0.80) + 1.5 * np.maximum(0.0, call_ratio - 0.80)
             + 0.45 * addon_data + 0.35 * addon_voice + 0.04 * overage + rng.normal(0.0, 0.45, rows))
    upgraded = ((rng.random(rows) < 1.0 / (1.0 + np.exp(-logit))) & (plans != "Unlimited")).astype(int)

    return pd.DataFrame({
        "customer_id": [f"TEL-{10000 + i}" for i in range(rows)], "region": regions,
        "plan_type": plan_types, "current_plan": plans, "tenure_months": rng.integers(2, 60, size=rows),
        "monthly_fee": [PLANS[p]["fee"] for p in plans], "data_limit_gb": data_cap,
        "call_limit_mins": call_cap, "data_used_gb": data_used, "call_minutes": call_mins,
        "intl_mins": intl_mins, "addon_data_packs": addon_data, "addon_voice_packs": addon_voice,
        "ott_addon": ott_addon, "overage_fee": overage, "upgraded": upgraded,
    })


def add_metrics(df):
    df = df.copy()
    df["data_usage_pct"] = np.round((df["data_used_gb"] / df["data_limit_gb"]) * 100, 1)
    df["call_usage_pct"] = np.round((df["call_minutes"] / df["call_limit_mins"]) * 100, 1)
    df["total_addons"] = df["addon_data_packs"] + df["addon_voice_packs"] + df["ott_addon"]
    df["addon_spend"] = df["addon_data_packs"] * 6 + df["addon_voice_packs"] * 5 + df["ott_addon"] * 8
    df["total_monthly_bill"] = np.round(df["monthly_fee"] + df["addon_spend"] + df["overage_fee"], 2)
    df["high_utilization_flag"] = ((df["data_usage_pct"] >= 90) | (df["call_usage_pct"] >= 90)).astype(int)
    return df


def save_charts(df, summary):
    plt.style.use("seaborn-v0_8-whitegrid")
    ax = summary[["data_usage_pct", "call_usage_pct"]].plot(kind="bar", figsize=(8, 4.6), color=["#1d4ed8", "#0d9488"])
    ax.axhline(90, color="#dc2626", linestyle="--", linewidth=1.2, label="90% Threshold")
    ax.set_title("Average Data & Call Utilization by Plan")
    ax.set_ylabel("Utilization (%)")
    ax.set_xticklabels(PLAN_ORDER, rotation=0)
    ax.legend()
    plt.tight_layout()
    plt.savefig("outputs/usage_by_plan.png", dpi=150)
    plt.close()

    addon_rate = df.groupby("total_addons")["upgraded"].mean() * 100
    plt.figure(figsize=(7.2, 4.2))
    plt.plot(addon_rate.index, addon_rate.values, marker="o", linewidth=2, color="#6d28d9")
    plt.title("Plan Upgrade Rate vs. Add-On Adoption")
    plt.xlabel("Active Add-Ons")
    plt.ylabel("Upgrade Rate (%)")
    plt.tight_layout()
    plt.savefig("outputs/addon_impact.png", dpi=150)
    plt.close()


def segment_customers(df):
    cols = ["data_usage_pct", "call_usage_pct", "total_addons", "overage_fee"]
    scaled = StandardScaler().fit_transform(df[cols])
    df = df.copy()
    df["cluster_id"] = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(scaled)

    # Sort clusters by average data usage so segment names stay consistent across runs
    order = df.groupby("cluster_id")["data_usage_pct"].mean().sort_values().index.tolist()
    df["segment"] = df["cluster_id"].map({
        order[0]: "Low-Usage Savers",
        order[1]: "Steady Mainstream",
        order[2]: "High-Utilization Heavy Users",
    })

    palette = {"Low-Usage Savers": "#0d9488", "Steady Mainstream": "#1d4ed8", "High-Utilization Heavy Users": "#dc2626"}
    plt.figure(figsize=(7.5, 5))
    for seg, color in palette.items():
        part = df[df["segment"] == seg]
        plt.scatter(part["data_usage_pct"], part["call_usage_pct"], c=color, label=f"{seg} ({len(part)})", alpha=0.6, s=30)
    plt.axvline(90, color="gray", linestyle="--", alpha=0.5)
    plt.axhline(90, color="gray", linestyle="--", alpha=0.5)
    plt.title("Customer Usage Segments (K-Means)")
    plt.xlabel("Data Utilization (%)")
    plt.ylabel("Call Utilization (%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/customer_segments.png", dpi=150)
    plt.close()
    return df


def train_and_recommend(df):
    # Exclude Unlimited subscribers during training because they cannot upgrade further
    train_df = df[df["current_plan"] != "Unlimited"].copy()
    plan_code = {"Basic": 0, "Standard": 1, "Plus": 2, "Unlimited": 3}
    train_df["plan_code"] = train_df["current_plan"].map(plan_code)

    features = ["plan_code", "tenure_months", "data_used_gb", "call_minutes", "intl_mins",
                "total_addons", "overage_fee", "data_usage_pct", "call_usage_pct", "total_monthly_bill"]
    X_train, X_test, y_train, y_test = train_test_split(
        train_df[features], train_df["upgraded"], test_size=0.25, stratify=train_df["upgraded"], random_state=42
    )

    rf = RandomForestClassifier(n_estimators=150, max_depth=8, class_weight="balanced", random_state=42)
    rf.fit(X_train, y_train)
    preds, probs = rf.predict(X_test), rf.predict_proba(X_test)[:, 1]
    print(f"\nRandom Forest -> Accuracy: {accuracy_score(y_test, preds):.3f} | ROC-AUC: {roc_auc_score(y_test, probs):.3f}")
    print(classification_report(y_test, preds))

    plt.figure(figsize=(7.2, 4.4))
    pd.Series(rf.feature_importances_, index=features).sort_values().plot(kind="barh", color="#1d4ed8")
    plt.title("Upgrade Model Feature Importance")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig("outputs/feature_importance.png", dpi=150)
    plt.close()

    scored = df.copy()
    scored["plan_code"] = scored["current_plan"].map(plan_code)
    scored["upgrade_probability"] = np.where(
        scored["current_plan"] == "Unlimited", 0.0, np.round(rf.predict_proba(scored[features])[:, 1], 3)
    )
    next_tier = scored["current_plan"].map(lambda p: PLANS[p]["next"] or "Unlimited")
    scored["recommended_plan"] = np.where(scored["upgrade_probability"] >= 0.55, next_tier, scored["current_plan"])
    scored["upgrade_priority"] = np.where(
        scored["current_plan"] == "Unlimited", "Top Tier",
        np.where(scored["upgrade_probability"] >= 0.70, "High",
        np.where(scored["upgrade_probability"] >= 0.55, "Medium", "Retain"))
    )
    scored["projected_fee_uplift"] = np.where(
        scored["recommended_plan"] != scored["current_plan"],
        scored["recommended_plan"].map(lambda p: PLANS[p]["fee"]) - scored["monthly_fee"], 0
    )
    return scored


def export_powerbi_tables(df):
    pd.DataFrame([
        {"plan_name": k, "monthly_fee": v["fee"], "data_limit_gb": v["data_gb"],
         "call_limit_mins": v["call_mins"], "next_upgrade_plan": v["next"] or "None"}
        for k, v in PLANS.items()
    ]).to_csv("powerbi/dim_plans.csv", index=False)

    df.drop(columns=["data_limit_gb", "call_limit_mins", "cluster_id", "plan_code"]).to_csv("powerbi/fact_customer_usage.csv", index=False)
    df.groupby("segment").agg(
        customers=("customer_id", "count"), avg_data_usage_pct=("data_usage_pct", "mean"),
        avg_call_usage_pct=("call_usage_pct", "mean"), avg_overage_fee=("overage_fee", "mean"),
        avg_upgrade_prob=("upgrade_probability", "mean"),
        upgrade_candidates=("upgrade_priority", lambda s: s.isin(["High", "Medium"]).sum()),
    ).round(2).reset_index().to_csv("powerbi/segment_summary.csv", index=False)


if __name__ == "__main__":
    for folder in ("data", "outputs", "powerbi"):
        os.makedirs(folder, exist_ok=True)

    raw_df = build_sample_dataset()
    raw_df.to_csv("data/telecom_usage.csv", index=False)
    df = add_metrics(raw_df)

    plan_summary = df.groupby("current_plan")[["data_usage_pct", "call_usage_pct", "total_addons", "overage_fee", "upgraded"]].mean().reindex(PLAN_ORDER).round(2)
    print("Plan Usage Summary:\n", plan_summary.to_string())

    save_charts(df, plan_summary)
    df = segment_customers(df)
    final_df = train_and_recommend(df)

    final_df.sort_values("upgrade_probability", ascending=False).to_csv("outputs/upgrade_recommendations.csv", index=False)
    export_powerbi_tables(final_df)
    print("\nUpgrade Priority Breakdown:\n", final_df["upgrade_priority"].value_counts().to_string())
