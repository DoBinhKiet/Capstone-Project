import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

df = pd.read_csv("analysis_ready_v10.csv", parse_dates=["award_date"])
df["date"] = df["award_date"].fillna(df["publication_date"])
df["post"] = (df["date"] >= "2024-01-01").astype(int)
df["construction"] = (df["sector"] == "Construction").astype(int)
df["consulting"] = df["sector"].str.contains("Consulting|consulting", na=False).astype(int)
df["small_bid"] = (df["package_price"] <= 5e9).astype(int)
df["log_price"] = np.log(df["package_price"].clip(lower=1))
df["savings_rate"] = ((df["package_price"] - df["winning_bid"]) / df["package_price"]).clip(-0.5, 1.0)
df["single_bid"] = (df["num_bidders"] == 1).astype(int)
df["year_month"] = pd.to_datetime(df["date"]).dt.to_period("M").astype(str)

sample = df[(df["construction"]==1) | ((df["construction"]==0) & (df["small_bid"]==1) & (df["consulting"]==0))].copy()

show_vars = ["Intercept","post","construction","small_bid","post:construction","post:small_bid","construction:small_bid","post:construction:small_bid","log_price"]

for col, name in [("num_bidders","Bidders"),("single_bid","SingleBid"),("savings_rate","Savings")]:
    sub = sample.dropna(subset=[col,"log_price","province","year_month"]).copy()
    sub = sub[sub["province"].str.strip() != ""]
    formula = col + " ~ post * construction * small_bid + log_price + C(province) + C(year_month)"
    model = smf.ols(formula, data=sub).fit(cov_type="cluster", cov_kwds={"groups": sub["province"]})
    print(f"--- {name} ---")
    for var in show_vars:
        if var in model.params:
            s = "***" if model.pvalues[var]<0.01 else "**" if model.pvalues[var]<0.05 else "*" if model.pvalues[var]<0.1 else ""
            print(f"  {var:>35s}: {model.params[var]:+.4f}{s}  (SE={model.bse[var]:.4f})")
    n = int(model.nobs)
    r2 = model.rsquared
    print(f"  {'N':>35s}: {n}")
    print(f"  {'R2':>35s}: {r2:.4f}")
    print()
