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
df["year_month"] = pd.to_datetime(df["date"]).dt.to_period("M").astype(str)
df["single_bid"] = (df["num_bidders"] == 1).astype(int)
df["savings_rate"] = ((df["package_price"] - df["winning_bid"]) / df["package_price"]).clip(-0.5, 1.0)
df["consulting"] = df["sector"].astype(str).str.contains("Consulting|consulting", na=False).astype(int)

sample = df[(df["small_bid"]==1) & (df["consulting"]==0) & df["province"].notna()].copy()
sample = sample[sample["province"].str.strip() != ""]

cons = df[(df["construction"]==1) & df["province"].notna()].copy()
cons = cons[cons["province"].str.strip() != ""]

ddd_sample = df[(df["consulting"]==0) & df["province"].notna()].copy()
ddd_sample = ddd_sample[ddd_sample["province"].str.strip() != ""]

outcomes = [("num_bidders", "Number of Bidders"), ("single_bid", "Single-Bid"), ("savings_rate", "Savings Rate")]

print("=" * 80)
print("APPENDIX TABLE A1: Full Within-Construction DiD")
print("=" * 80)
for col, name in outcomes:
    subsample = cons.dropna(subset=[col, "log_price", "province", "year_month"]).copy()
    formula = f"{col} ~ post * small_bid + log_price + C(province) + C(year_month)"
    try:
        model = smf.ols(formula, data=subsample).fit(cov_type="cluster", cov_kwds={"groups": subsample["province"]})
        print(f"\n--- {name} ---")
        for var in ["Intercept", "post", "small_bid", "post:small_bid", "log_price"]:
            if var in model.params:
                stars = "***" if model.pvalues[var] < 0.01 else "**" if model.pvalues[var] < 0.05 else "*" if model.pvalues[var] < 0.1 else ""
                print(f"  {var:>20s}: {model.params[var]:+.4f}{stars}  (SE={model.bse[var]:.4f}, p={model.pvalues[var]:.4f})")
        print(f"  {'N':>20s}: {int(model.nobs)}")
        print(f"  {'R-squared':>20s}: {model.rsquared:.4f}")
    except Exception as e:
        print(f"  {name}: FAILED ({e})")

print("\n" + "=" * 80)
print("APPENDIX TABLE A2: Full DDD")
print("=" * 80)
for col, name in outcomes:
    subsample = ddd_sample.dropna(subset=[col, "log_price", "province", "year_month"]).copy()
    formula = f"{col} ~ post * construction * small_bid + log_price + C(province) + C(year_month)"
    try:
        model = smf.ols(formula, data=subsample).fit(cov_type="cluster", cov_kwds={"groups": subsample["province"]})
        print(f"\n--- {name} ---")
        for var in ["Intercept", "post", "construction", "small_bid", "post:construction", "post:small_bid", "construction:small_bid", "post:construction:small_bid", "log_price"]:
            if var in model.params:
                stars = "***" if model.pvalues[var] < 0.01 else "**" if model.pvalues[var] < 0.05 else "*" if model.pvalues[var] < 0.1 else ""
                print(f"  {var:>35s}: {model.params[var]:+.4f}{stars}  (SE={model.bse[var]:.4f}, p={model.pvalues[var]:.4f})")
        print(f"  {'N':>35s}: {int(model.nobs)}")
        print(f"  {'R-squared':>35s}: {model.rsquared:.4f}")
    except Exception as e:
        print(f"  {name}: FAILED ({e})")