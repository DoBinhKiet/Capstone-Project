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
df["small_bid"] = (df["package_price"] <= 5e9).astype(int)
df["log_price"] = np.log(df["package_price"].clip(lower=1))
df["savings_rate"] = ((df["package_price"] - df["winning_bid"]) / df["package_price"]).clip(-0.5, 1.0)
df["single_bid"] = (df["num_bidders"] == 1).astype(int)

date_periods = pd.to_datetime(df["date"]).dt.to_period("M")
reform = pd.Period("2024-01", "M")
df["months_from_reform"] = date_periods.apply(lambda x: (x - reform).n if pd.notna(x) else np.nan)

# Within-construction sample only
cons = df[(df["construction"] == 1) & df["province"].notna()].copy()
cons = cons[cons["province"].str.strip() != ""]

outcomes = [
    ("num_bidders", "Number of Bidders"),
    ("single_bid", "Single-Bid"),
    ("savings_rate", "Savings Rate"),
]

# Step 1: Run event study to get pre-period coefficients
print("=" * 70)
print("WITHIN-CONSTRUCTION RAMBACHAN-ROTH SENSITIVITY")
print("=" * 70)

# Reference period: month -1
pre_months = list(range(-15, 0))  # -15 to -1, excluding -1 as reference
post_months = list(range(0, 26))
all_months = pre_months + post_months
ref_month = -1

results = {}

for col, name in outcomes:
    sub = cons.dropna(subset=[col, "log_price", "province"]).copy()
    sub = sub[sub["months_from_reform"].between(-15, 25)]
    sub["year_month"] = pd.to_datetime(sub["date"]).dt.to_period("M").astype(str)

    # Create dummies for each month relative to reform, interacted with small_bid
    for m in all_months:
        if m == ref_month:
            continue
        tag = f"pre{abs(m)}" if m < 0 else f"post{m}"
        sub[tag] = ((sub["months_from_reform"] == m) & (sub["small_bid"] == 1)).astype(int)

    month_vars = [(f"pre{abs(m)}" if m < 0 else f"post{m}") for m in all_months if m != ref_month]
    formula = f"{col} ~ small_bid + " + " + ".join(month_vars) + " + log_price + C(province) + C(year_month)"

    try:
        model = smf.ols(formula, data=sub).fit(cov_type="cluster", cov_kwds={"groups": sub["province"]})

        pre_coefs = []
        pre_ses = []
        post_coefs = []
        post_ses = []

        for m in pre_months:
            if m == ref_month:
                continue
            key = f"pre{abs(m)}" if m < 0 else f"post{m}"
            if key in model.params:
                pre_coefs.append(model.params[key])
                pre_ses.append(model.bse[key])

        for m in post_months:
            key = f"pre{abs(m)}" if m < 0 else f"post{m}"
            if key in model.params:
                post_coefs.append(model.params[key])
                post_ses.append(model.bse[key])

        # Compute max pre-period violation (max absolute pre-trend deviation)
        pre_coefs = np.array(pre_coefs)
        pre_ses = np.array(pre_ses)
        post_coefs = np.array(post_coefs)
        post_ses = np.array(post_ses)

        max_pre_violation = np.max(np.abs(pre_coefs))

        # Average post-period treatment effect
        avg_post = np.mean(post_coefs)
        avg_post_se = np.sqrt(np.mean(post_ses ** 2))

        print(f"\n--- {name} ---")
        print(f"  Max pre-period |coefficient|: {max_pre_violation:.4f}")
        print(f"  Avg post-period coefficient:   {avg_post:+.4f} (SE={avg_post_se:.4f})")

        # Rambachan-Roth: for each M, compute robust CI
        # CI = [avg_post - 1.96*SE - M*max_pre, avg_post + 1.96*SE + M*max_pre]
        M_values = np.linspace(0, 5, 200)
        lower = avg_post - 1.96 * avg_post_se - M_values * max_pre_violation
        upper = avg_post + 1.96 * avg_post_se + M_values * max_pre_violation

        # Find breakdown M: smallest M where CI contains zero
        contains_zero = (lower <= 0) & (upper >= 0)
        if contains_zero[0]:
            breakdown_M = 0.0
        elif contains_zero.any():
            breakdown_M = M_values[contains_zero][0]
        else:
            breakdown_M = float("inf")

        print(f"  Breakdown M (CI first contains 0): {breakdown_M:.4f}")

        results[col] = {
            "name": name,
            "M_values": M_values,
            "lower": lower,
            "upper": upper,
            "avg_post": avg_post,
            "breakdown_M": breakdown_M,
            "max_pre": max_pre_violation,
        }

    except Exception as e:
        print(f"  {name}: FAILED ({e})")

# Step 2: Plot
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

for ax, (col, name) in zip(axes, outcomes):
    if col not in results:
        ax.set_title(name)
        ax.text(0.5, 0.5, "FAILED", ha="center", va="center", transform=ax.transAxes)
        continue

    r = results[col]
    ax.fill_between(r["M_values"], r["lower"], r["upper"], alpha=0.25, color="steelblue")
    ax.plot(r["M_values"], np.full_like(r["M_values"], r["avg_post"]), "b-", linewidth=1)
    ax.axhline(0, color="red", linestyle="--", linewidth=0.8)
    ax.set_xlabel("M (max trend violation)")
    ax.set_title(name)
    ax.set_ylabel("Treatment Effect")

    # Mark breakdown M
    if r["breakdown_M"] < 5 and r["breakdown_M"] > 0:
        ax.axvline(r["breakdown_M"], color="gray", linestyle=":", linewidth=0.8, alpha=0.7)

axes[0].set_ylabel("Treatment Effect")
plt.suptitle("Rambachan-Roth Sensitivity: Within-Construction DiD", y=1.02)
plt.tight_layout()

out = os.path.join(FIGDIR, "rambachan_roth_within_construction.pdf")
plt.savefig(out, dpi=300, bbox_inches="tight")
plt.close()
print(f"\nSaved: {out}")

# Compare with cross-sector
print("\n" + "=" * 70)
print("COMPARISON: Breakdown M values")
print("  Cross-sector (from earlier): ~0.001 for all outcomes")
for col, name in outcomes:
    if col in results:
        print(f"  Within-construction {name}: {results[col]['breakdown_M']:.4f}")
print("=" * 70)