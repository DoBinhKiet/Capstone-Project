"""
Figures for Within-Construction DiD
====================================
1. Parallel trends: monthly means for ≤5B vs >5B construction
2. Event study: month-by-month coefficients with small_bid as treatment
Saves to figures/ with _within_construction suffix.
"""

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os

DATA = os.path.expanduser("~/Downloads/scraper_v10/analysis_ready_v10.csv")
FIGDIR = os.path.expanduser("~/Downloads/scraper_v10/figures")
os.makedirs(FIGDIR, exist_ok=True)

df = pd.read_csv(DATA, parse_dates=["award_date"])
df["date"] = df["award_date"].fillna(df["publication_date"])
df["post"] = (df["date"] >= "2024-01-01").astype(int)
df["construction"] = (df["sector"] == "Construction").astype(int)
df["small_bid"] = (df["package_price"] <= 5_000_000_000).astype(int)
df["log_price"] = np.log(df["package_price"].clip(lower=1))
df["savings_rate"] = ((df["package_price"] - df["winning_bid"]) / df["package_price"]).clip(-0.5, 1.0)
df["single_bid"] = (df["num_bidders"] == 1).astype(int)
df["date_dt"] = pd.to_datetime(df["date"])
df["year_month"] = df["date_dt"].dt.to_period("M")

# Construction only
sample = df[df["construction"] == 1].copy()
sample = sample.dropna(subset=["savings_rate", "log_price", "province"])
sample = sample[sample["province"].str.strip() != ""]
sample["prov_str"] = sample["province"].astype(str)

REFORM = pd.Timestamp("2024-01-01")

outcomes = {
    "num_bidders": "Number of Bidders",
    "single_bid": "Single-Bid Indicator",
    "savings_rate": "Savings Rate",
}

# =========================================================================
# FIGURE 1: Parallel Trends
# =========================================================================
print("Generating parallel trends figure...")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for idx, (outcome, label) in enumerate(outcomes.items()):
    ax = axes[idx]
    for grp, grp_label, color in [
        (1, "Construction ≤5B (Treatment)", "steelblue"),
        (0, "Construction >5B (Control)", "coral"),
    ]:
        monthly = (
            sample[sample["small_bid"] == grp]
            .groupby("year_month")[outcome]
            .mean()
        )
        x = monthly.index.to_timestamp()
        ax.plot(x, monthly.values, "o-", label=grp_label, color=color, markersize=3)

    ax.axvline(REFORM, color="red", linewidth=0.8, linestyle="--", label="Reform")
    ax.set_title(label)
    ax.set_xlabel("")
    ax.legend(fontsize=7)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.tick_params(axis="x", labelsize=7)

plt.tight_layout()
path = os.path.join(FIGDIR, "parallel_trends_within_construction.pdf")
plt.savefig(path, dpi=300, bbox_inches="tight")
plt.close()
print(f"  Saved: {path}")


# =========================================================================
# FIGURE 2: Event Study
# =========================================================================
print("Generating event study figure...")

# Relative month
reform_month_num = (REFORM.year - sample["date_dt"].min().year) * 12 + \
                   REFORM.month - sample["date_dt"].min().month
sample["month_num"] = (
    (sample["date_dt"].dt.year - sample["date_dt"].min().year) * 12 +
    sample["date_dt"].dt.month - sample["date_dt"].min().month
)
sample["rel_month"] = sample["month_num"] - reform_month_num
sample["rel_str"] = sample["rel_month"].astype(str)

# Drop reference period k=-1
sample_es = sample[sample["rel_month"] != -1].copy()

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for idx, (outcome, label) in enumerate(outcomes.items()):
    ax = axes[idx]

    formula = (
        f"{outcome} ~ C(rel_str):small_bid + log_price + C(prov_str)"
    )
    try:
        sub = sample_es.dropna(subset=[outcome])
        model = smf.ols(formula, data=sub).fit(
            cov_type="cluster", cov_kwds={"groups": sub["prov_str"]})

        coefs = []
        for k in sorted(sample["rel_month"].unique()):
            if k == -1:
                coefs.append({"k": k, "beta": 0, "se": 0, "ci_lo": 0, "ci_hi": 0})
                continue
            matching = [p for p in model.params.index
                       if str(int(k)) in p and "small_bid" in p]
            if matching:
                pname = matching[0]
                b = model.params[pname]
                s = model.bse[pname]
                coefs.append({"k": k, "beta": b, "se": s,
                              "ci_lo": b - 1.96 * s, "ci_hi": b + 1.96 * s})

        if coefs:
            cdf = pd.DataFrame(coefs)
            ax.fill_between(cdf["k"], cdf["ci_lo"], cdf["ci_hi"],
                            alpha=0.2, color="steelblue")
            ax.plot(cdf["k"], cdf["beta"], "o-", color="steelblue", markersize=3)
            ax.axhline(0, color="black", linewidth=0.5)
            ax.axvline(-0.5, color="red", linewidth=0.8, linestyle="--", label="Reform")
            ax.set_xlabel("Months Relative to Reform")
            ax.set_ylabel(f"Coefficient ({label})")
            ax.set_title(label)
            ax.legend(fontsize=8)
    except Exception as e:
        print(f"  {label}: Event study failed ({e})")
        ax.set_title(f"{label} (failed)")

plt.tight_layout()
path = os.path.join(FIGDIR, "event_study_within_construction.pdf")
plt.savefig(path, dpi=300, bbox_inches="tight")
plt.close()
print(f"  Saved: {path}")

print("\nDone. Existing figures are untouched.")
