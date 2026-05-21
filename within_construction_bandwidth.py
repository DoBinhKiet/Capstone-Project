import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt

DATA = r"C:\Users\KIETLINH\Downloads\scraper_v10\analysis_ready_v10.csv"
FIGDIR = r"C:\Users\KIETLINH\Downloads\scraper_v10\figures"
os.makedirs(FIGDIR, exist_ok=True)

df = pd.read_csv(DATA, parse_dates=["award_date"])
df["date"] = df["award_date"].fillna(df["publication_date"])
df["construction"] = (df["sector"] == "Construction").astype(int)
df["post"] = (df["date"] >= "2024-01-01").astype(int)
df["small_bid"] = (df["package_price"] <= 5e9).astype(int)
df["log_price"] = np.log(df["package_price"].clip(lower=1))
df["year_month"] = pd.to_datetime(df["date"]).dt.to_period("M").astype(str)
date_periods = pd.to_datetime(df["date"]).dt.to_period("M")
reform = pd.Period("2024-01", "M")
df["months_from_reform"] = date_periods.apply(lambda x: (x - reform).n if pd.notna(x) else np.nan)

# Within-construction sample only
cons = df[(df["construction"] == 1) & df["province"].notna()].copy()
cons = cons[cons["province"].str.strip() != ""]

outcomes = ["num_bidders", "single_bid", "savings_rate"]
cons["single_bid"] = (cons["num_bidders"] == 1).astype(int)
cons["savings_rate"] = ((cons["package_price"] - cons["winning_bid"]) / cons["package_price"]).clip(-0.5, 1.0)

bandwidths = list(range(4, 16))
results = {o: {"bw": [], "coef": [], "se": [], "pval": [], "n": []} for o in outcomes}

for bw in bandwidths:
    sample = cons[cons["months_from_reform"].between(-bw, bw)].copy()
    for outcome in outcomes:
        try:
            formula = f"{outcome} ~ post * small_bid + log_price + C(province) + C(year_month)"
            model = smf.ols(formula, data=sample).fit(cov_type="cluster", cov_kwds={"groups": sample["province"]})
            key = "post:small_bid"
            results[outcome]["bw"].append(bw)
            results[outcome]["coef"].append(model.params.get(key, np.nan))
            results[outcome]["se"].append(model.bse.get(key, np.nan))
            results[outcome]["pval"].append(model.pvalues.get(key, np.nan))
            results[outcome]["n"].append(int(model.nobs))
        except Exception as e:
            print(f"  BW={bw}, {outcome}: FAILED ({e})")
            results[outcome]["bw"].append(bw)
            results[outcome]["coef"].append(np.nan)
            results[outcome]["se"].append(np.nan)
            results[outcome]["pval"].append(np.nan)
            results[outcome]["n"].append(0)

# Print results
print("=== Within-Construction Bandwidth Sensitivity ===")
print(f"{'BW':>4} | {'Bidders coef':>12} {'p':>8} | {'SingleBid coef':>14} {'p':>8} | {'Savings coef':>13} {'p':>8} | {'N':>6}")
print("-" * 95)
for i in range(len(bandwidths)):
    bw = bandwidths[i]
    bc = results["num_bidders"]["coef"][i]
    bp = results["num_bidders"]["pval"][i]
    sc = results["single_bid"]["coef"][i]
    sp = results["single_bid"]["pval"][i]
    rc = results["savings_rate"]["coef"][i]
    rp = results["savings_rate"]["pval"][i]
    n = results["num_bidders"]["n"][i]
    stars_b = "***" if bp < 0.01 else "**" if bp < 0.05 else "*" if bp < 0.1 else ""
    stars_s = "***" if sp < 0.01 else "**" if sp < 0.05 else "*" if sp < 0.1 else ""
    stars_r = "***" if rp < 0.01 else "**" if rp < 0.05 else "*" if rp < 0.1 else ""
    print(f"  {bw:>2} | {bc:>+10.4f}{stars_b:>3} {bp:>7.4f} | {sc:>+12.4f}{stars_s:>3} {sp:>7.4f} | {rc:>+11.4f}{stars_r:>3} {rp:>7.4f} | {n:>6}")

# Plot
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
titles = ["Number of Bidders", "Single-Bid Indicator", "Savings Rate"]

for ax, outcome, title in zip(axes, outcomes, titles):
    coefs = np.array(results[outcome]["coef"])
    ses = np.array(results[outcome]["se"])
    bws = np.array(results[outcome]["bw"])
    
    ax.fill_between(bws, coefs - 1.96*ses, coefs + 1.96*ses, alpha=0.2, color="steelblue")
    ax.plot(bws, coefs, "o-", color="steelblue", markersize=5)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xlabel("Bandwidth (months)")
    ax.set_title(title)
    ax.set_xticks(bandwidths)

axes[0].set_ylabel("Coefficient on Post × Small")
plt.tight_layout()
out = os.path.join(FIGDIR, "within_construction_bandwidth.pdf")
plt.savefig(out, dpi=300, bbox_inches="tight")
plt.close()
print(f"\nSaved: {out}")