import os
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

DATA = r"C:\Users\KIETLINH\Downloads\scraper_v10\analysis_ready_v10.csv"

df = pd.read_csv(DATA, parse_dates=["award_date"])
df["date"] = df["award_date"].fillna(df["publication_date"])
df["post"] = (df["date"] >= "2024-01-01").astype(int)
df["construction"] = (df["sector"] == "Construction").astype(int)
df["small_bid"] = (df["package_price"] <= 5e9).astype(int)
df["log_price"] = np.log(df["package_price"].clip(lower=1))
df["savings_rate"] = ((df["package_price"] - df["winning_bid"]) / df["package_price"]).clip(-0.5, 1.0)
df["single_bid"] = (df["num_bidders"] == 1).astype(int)
df["year_month"] = pd.to_datetime(df["date"]).dt.to_period("M").astype(str)

cons = df[(df["construction"] == 1) & df["province"].notna()].copy()
cons = cons[cons["province"].str.strip() != ""]
cons["month_num"] = (pd.to_datetime(cons["date"]).dt.year - 2022) * 12 + pd.to_datetime(cons["date"]).dt.month

outcomes = [("num_bidders", "Number of Bidders"), ("single_bid", "Single-Bid"), ("savings_rate", "Savings Rate")]

def run_did(data, label, formula_suffix=""):
    print(f"\n--- {label} (N={len(data)}) ---")
    for col, name in outcomes:
        sub = data.dropna(subset=[col, "log_price", "province", "year_month"]).copy()
        formula = f"{col} ~ post * small_bid + log_price + C(province) + C(year_month){formula_suffix}"
        try:
            model = smf.ols(formula, data=sub).fit(cov_type="cluster", cov_kwds={"groups": sub["province"]})
            b3 = model.params.get("post:small_bid", np.nan)
            se3 = model.bse.get("post:small_bid", np.nan)
            p3 = model.pvalues.get("post:small_bid", np.nan)
            stars = "***" if p3 < 0.01 else "**" if p3 < 0.05 else "*" if p3 < 0.1 else ""
            print(f"  {name:25s}: b3={b3:+.4f}{stars} (SE={se3:.4f}, p={p3:.4f}, N={int(model.nobs)})")
        except Exception as e:
            print(f"  {name:25s}: FAILED ({e})")

print("=" * 70)
print("WITHIN-CONSTRUCTION ROBUSTNESS CHECKS")
print("=" * 70)

# 1. Baseline (for comparison)
run_did(cons, "Baseline (full sample)")

# 2. Province time trends
print("\n" + "=" * 70)
print("1. PROVINCE TIME TRENDS")
run_did(cons, "Province linear trends", formula_suffix=" + C(province):month_num")

# 3. Donut (exclude Dec 2023 and Jan 2024)
print("\n" + "=" * 70)
print("2. DONUT SPECIFICATION")
donut = cons[~((pd.to_datetime(cons["date"]).dt.year == 2023) & (pd.to_datetime(cons["date"]).dt.month == 12)) & ~((pd.to_datetime(cons["date"]).dt.year == 2024) & (pd.to_datetime(cons["date"]).dt.month == 1))].copy()
run_did(donut, "Donut (exclude Dec 2023, Jan 2024)")

# 4. Pre-merger subsample
print("\n" + "=" * 70)
print("3. PRE-MERGER SUBSAMPLE")
premerger = cons[pd.to_datetime(cons["date"]) < "2025-07-01"].copy()
run_did(premerger, "Pre-merger (before Jul 2025)")