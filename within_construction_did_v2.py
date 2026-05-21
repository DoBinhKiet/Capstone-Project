"""
Within-Construction DiD: Small vs Large Construction
=====================================================
Treatment: Construction ≤5B (subject to SME set-aside)
Control:   Construction >5B (not subject to set-aside)
Treatment indicator: small_bid

Addresses parallel trends concern by comparing within the same sector.
Runs full sample + narrow windows (±6, ±9, ±12 months).
"""

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import os

DATA = os.path.expanduser("~/Downloads/scraper_v10/analysis_ready_v10.csv")

df = pd.read_csv(DATA, parse_dates=["award_date"])
df["date"] = df["award_date"].fillna(df["publication_date"])
df["post"] = (df["date"] >= "2024-01-01").astype(int)
df["construction"] = (df["sector"] == "Construction").astype(int)
df["small_bid"] = (df["package_price"] <= 5_000_000_000).astype(int)
df["log_price"] = np.log(df["package_price"].clip(lower=1))
df["savings_rate"] = ((df["package_price"] - df["winning_bid"]) / df["package_price"]).clip(-0.5, 1.0)
df["single_bid"] = (df["num_bidders"] == 1).astype(int)
df["year_month"] = pd.to_datetime(df["date"]).dt.to_period("M")
df["ym_str"] = df["year_month"].astype(str)

# Sample: construction only (both small and large)
sample = df[df["construction"] == 1].copy()
sample = sample.dropna(subset=["savings_rate", "log_price", "province"])
sample = sample[sample["province"].str.strip() != ""]
sample["prov_str"] = sample["province"].astype(str)

REFORM = pd.Timestamp("2024-01-01")

outcomes = {
    "num_bidders": "Number of Bidders",
    "single_bid": "Single-Bid",
    "savings_rate": "Savings Rate",
}

def run_did(data, label):
    n_treat = data["small_bid"].sum()
    n_ctrl = (~data["small_bid"].astype(bool)).sum()
    print(f"\n  {label}: N={len(data)}, treatment(le5B)={n_treat}, control(gt5B)={n_ctrl}")
    
    for outcome, name in outcomes.items():
        formula = f"{outcome} ~ post * small_bid + log_price + C(prov_str) + C(ym_str)"
        try:
            sub = data.dropna(subset=[outcome])
            model = smf.ols(formula, data=sub).fit(
                cov_type="cluster", cov_kwds={"groups": sub["prov_str"]})
            b3 = model.params.get("post:small_bid", np.nan)
            se3 = model.bse.get("post:small_bid", np.nan)
            p3 = model.pvalues.get("post:small_bid", np.nan)
            stars = "***" if p3 < 0.01 else "**" if p3 < 0.05 else "*" if p3 < 0.1 else ""
            print(f"    {name:25s}: b3={b3:+.4f}{stars} (SE={se3:.4f}, p={p3:.4f}, N={int(model.nobs)})")
        except Exception as e:
            print(f"    {name:25s}: Failed ({e})")


print("=" * 60)
print("WITHIN-CONSTRUCTION DiD: XL_le5B (treatment) vs XL_gt5B (control)")
print("=" * 60)

# Descriptive stats
print("\n=== Descriptive Statistics ===")
for label, mask in [
    ("Treatment Pre  (le5B, pre-reform)", (sample["small_bid"]==1) & (sample["post"]==0)),
    ("Treatment Post (le5B, post-reform)", (sample["small_bid"]==1) & (sample["post"]==1)),
    ("Control Pre    (gt5B, pre-reform)", (sample["small_bid"]==0) & (sample["post"]==0)),
    ("Control Post   (gt5B, post-reform)", (sample["small_bid"]==0) & (sample["post"]==1)),
]:
    sub = sample[mask]
    print(f"  {label}: N={len(sub)}, bidders={sub['num_bidders'].mean():.2f}, "
          f"single-bid={sub['single_bid'].mean()*100:.1f}%, "
          f"savings={sub['savings_rate'].mean()*100:.2f}%")

# Full sample
print("\n=== Full Sample ===")
run_did(sample, "Full window")

# Narrow windows
for bw in [12, 9, 6]:
    start = REFORM - pd.DateOffset(months=bw)
    end = REFORM + pd.DateOffset(months=bw)
    sub = sample[(sample["date"] >= start) & (sample["date"] < end)].copy()
    run_did(sub, f"+-{bw} months")

# Placebo tests (pre-reform only)
print("\n=== Placebo Tests (pre-reform data only) ===")
pre_data = sample[sample["post"] == 0].copy()
for placebo_date, label in [
    ("2023-07-01", "July 2023"),
    ("2023-10-01", "October 2023"),
]:
    pre_data["post_placebo"] = (pre_data["date"] >= placebo_date).astype(int)
    n_treat = pre_data["small_bid"].sum()
    n_ctrl = (~pre_data["small_bid"].astype(bool)).sum()
    print(f"\n  Placebo: {label} (N={len(pre_data)}, treat={n_treat}, ctrl={n_ctrl})")
    for outcome, name in outcomes.items():
        formula = f"{outcome} ~ post_placebo * small_bid + log_price + C(prov_str) + C(ym_str)"
        try:
            sub = pre_data.dropna(subset=[outcome])
            model = smf.ols(formula, data=sub).fit(
                cov_type="cluster", cov_kwds={"groups": sub["prov_str"]})
            b3 = model.params.get("post_placebo:small_bid", np.nan)
            p3 = model.pvalues.get("post_placebo:small_bid", np.nan)
            sig = "[SIG]" if p3 < 0.05 else "[n.s.]"
            print(f"    {name:25s}: b3={b3:+.4f} (p={p3:.3f}) {sig}")
        except Exception as e:
            print(f"    {name:25s}: Failed ({e})")

print("\n=== Summary ===")
print("Treatment indicator is small_bid (le5B), not construction.")
print("Both groups are construction - parallel trends should be more plausible.")
print("If placebo tests pass, the within-sector design is cleaner than cross-sector DiD.")
