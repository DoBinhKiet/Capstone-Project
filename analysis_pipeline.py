"""
=============================================================================
Analysis Pipeline for Vietnam Procurement Reform Study
Matches specifications in capstone.tex (Equations 3-5 + robustness)
=============================================================================
Run: python analysis_pipeline.py --data <path_to_csv>
Output: tables/ and figures/ directories with publication-ready results

Expected CSV columns (from scraper):
  bid_id, sector, package_price, winning_bid, num_bidders,
  publication_date, award_date, province, funding_source
=============================================================================
"""

import argparse
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

warnings.filterwarnings("ignore", category=FutureWarning)

# ── Configuration ──────────────────────────────────────────────────────────

REFORM_DATE = pd.Timestamp("2024-01-01")
PLATFORM_START = pd.Timestamp("2022-09-01")
THRESHOLD_VND = 5_000_000_000  # 5 billion VND

OUTCOMES = {
    "num_bidders":  {"label": "Number of Bidders",    "type": "continuous"},
    "single_bid":   {"label": "Single-Bid Indicator", "type": "binary"},
    "savings_rate": {"label": "Savings Rate",         "type": "continuous"},
}

PLACEBO_DATES = [pd.Timestamp("2023-07-01"), pd.Timestamp("2023-10-01")]
DONUT_MONTHS = 1  # Exclude Dec 2023 and Jan 2024
BANDWIDTH_MONTHS = [6, 9, 12]


# ── Data Loading & Cleaning ───────────────────────────────────────────────

def load_and_clean(path: str) -> pd.DataFrame:
    """Load raw CSV and construct analysis variables."""
    df = pd.read_csv(path, parse_dates=["publication_date", "award_date"])
    print(f"Loaded {len(df):,} raw observations")

    # ── Filters ────────────────────────────────────────────────────────
    # Drop international/ODA bids
    if "funding_source" in df.columns:
        df = df[df["funding_source"].str.contains("domestic|trong nuoc|nội địa",
                                                   case=False, na=True)]

    # Drop mixed sector
    df = df[~df["sector"].str.contains("mixed|hỗn hợp", case=False, na=False)]

    # ── Construct Variables ────────────────────────────────────────────

    # Date variable: prefer award_date, fall back to publication_date
    # (Flag for Section 8.4 measurement discussion)
    df["date"] = df["award_date"].fillna(df["publication_date"])
    df["date_source"] = np.where(df["award_date"].notna(), "award", "publication")

    # Post indicator (Eq. 3)
    df["post"] = (df["date"] >= REFORM_DATE).astype(int)

    # Construction indicator (Eq. 3)
    df["construction"] = df["sector"].str.fullmatch(
        "construction|xây lắp|xây dựng", case=False, na=False
    ).astype(int)

    # Consulting indicator (for exclusion from DiD)
    df["consulting"] = df["sector"].str.contains(
        "consulting|tư vấn", case=False, na=False
    ).astype(int)

    # Small bid indicator (≤5B VND)
    df["small_bid"] = (df["package_price"] <= THRESHOLD_VND).astype(int)

    # Outcome: savings rate (Eq. in Section 5.3)
    df["savings_rate"] = (
        (df["package_price"] - df["winning_bid"]) / df["package_price"]
    )
    # Winsorize extreme values (likely data errors)
    df["savings_rate"] = df["savings_rate"].clip(-0.5, 1.0)

    # Outcome: single-bid indicator
    df["single_bid"] = (df["num_bidders"] == 1).astype(int)

    # Controls
    df["log_price"] = np.log(df["package_price"].clip(lower=1))

    # Time variables
    df["year_month"] = df["date"].dt.to_period("M")
    df["month_num"] = (
        (df["date"].dt.year - PLATFORM_START.year) * 12
        + df["date"].dt.month - PLATFORM_START.month
    )

    # Province (for FE + clustering)
    if "province" in df.columns:
        df["province"] = df["province"].astype("category")

    print(f"After cleaning: {len(df):,} observations")
    print(f"  Construction: {df['construction'].sum():,}")
    print(f"  Small (≤5B):  {df['small_bid'].sum():,}")
    print(f"  Post-reform:  {df['post'].sum():,}")
    print(f"  Date source:  {df['date_source'].value_counts().to_dict()}")

    return df


# ── Sample Construction ────────────────────────────────────────────────────

def did_sample(df: pd.DataFrame) -> pd.DataFrame:
    """DiD sample: small bids, non-consulting, non-mixed."""
    mask = (
        (df["small_bid"] == 1) &
        (df["consulting"] == 0)
    )
    sample = df[mask].copy()
    print(f"DiD sample: {len(sample):,} obs "
          f"(treatment={sample['construction'].sum():,}, "
          f"control={(~sample['construction'].astype(bool)).sum():,})")
    return sample


def its_sample(df: pd.DataFrame) -> pd.DataFrame:
    """ITS sample: all domestic bids, all prices, non-mixed, all sectors."""
    sample = df.copy()
    print(f"ITS sample: {len(sample):,} obs")
    return sample


# ── Summary Statistics ─────────────────────────────────────────────────────

def summary_statistics(df: pd.DataFrame, outdir: str) -> pd.DataFrame:
    """Table 1: Summary statistics by group × period."""
    groups = {
        "Treatment Pre":  (df["construction"] == 1) & (df["post"] == 0),
        "Treatment Post": (df["construction"] == 1) & (df["post"] == 1),
        "Control Pre":    (df["construction"] == 0) & (df["post"] == 0),
        "Control Post":   (df["construction"] == 0) & (df["post"] == 1),
    }

    stats_list = []
    for name, mask in groups.items():
        sub = df[mask]
        stats_list.append({
            "Group": name,
            "N": len(sub),
            "Avg Bidders": sub["num_bidders"].mean(),
            "Single-Bid %": sub["single_bid"].mean() * 100,
            "Avg Savings %": sub["savings_rate"].mean() * 100,
            "Median Price (B VND)": sub["package_price"].median() / 1e9,
        })

    table = pd.DataFrame(stats_list).set_index("Group")
    table.to_csv(os.path.join(outdir, "summary_statistics.csv"), float_format="%.2f")
    print("\n═══ Summary Statistics ═══")
    print(table.to_string(float_format=lambda x: f"{x:.2f}"))

    # Also produce a LaTeX version
    latex = table.to_latex(float_format="%.2f", caption="Summary Statistics by Group and Period",
                           label="tab:sumstats")
    with open(os.path.join(outdir, "summary_statistics.tex"), "w") as f:
        f.write(latex)

    return table


# ── Regression Utilities ───────────────────────────────────────────────────

def cluster_ols(formula: str, df: pd.DataFrame, cluster_col: str = "province"):
    """OLS with clustered standard errors."""
    model = smf.ols(formula, data=df).fit(
        cov_type="cluster",
        cov_kwds={"groups": df[cluster_col]},
        use_t=True,
    )
    return model


def format_regression_table(models: dict, outcomes: list, outpath: str):
    """Write a clean regression table to CSV and LaTeX."""
    rows = []
    for varname in ["Intercept", "post", "construction", "post:construction",
                    "month_num", "post:month_num", "log_price"]:
        row = {"Variable": varname}
        for label, model in models.items():
            if varname in model.params.index:
                coef = model.params[varname]
                se = model.bse[varname]
                pval = model.pvalues[varname]
                stars = "***" if pval < 0.01 else "**" if pval < 0.05 else "*" if pval < 0.1 else ""
                row[f"{label}_coef"] = f"{coef:.4f}{stars}"
                row[f"{label}_se"] = f"({se:.4f})"
            else:
                row[f"{label}_coef"] = ""
                row[f"{label}_se"] = ""
        rows.append(row)

    # Add N and R-squared
    n_row = {"Variable": "N"}
    r2_row = {"Variable": "R-squared"}
    for label, model in models.items():
        n_row[f"{label}_coef"] = f"{int(model.nobs):,}"
        n_row[f"{label}_se"] = ""
        r2_row[f"{label}_coef"] = f"{model.rsquared:.3f}"
        r2_row[f"{label}_se"] = ""
    rows.extend([n_row, r2_row])

    table = pd.DataFrame(rows)
    table.to_csv(outpath, index=False)
    print(f"  Saved: {outpath}")


# ── DiD Regression (Equation 3) ───────────────────────────────────────────

def run_did(df: pd.DataFrame, outdir: str) -> dict:
    """
    Y_{i,p,t} = a + b1*Post + b2*Construction + b3*(Post x Construction)
                + g*log(Price) + province_FE + month_year_FE + e
    """
    print("\n═══ DiD Regressions (Eq. 3) ═══")
    sample = did_sample(df)

    # Create dummies for FE
    sample["ym_str"] = sample["year_month"].astype(str)

    models = {}
    for outcome, meta in OUTCOMES.items():
        formula = (
            f"{outcome} ~ post * construction + log_price "
            f"+ C(province) + C(ym_str)"
        )
        model = cluster_ols(formula, sample.dropna(subset=[outcome, "log_price", "province"]))
        models[outcome] = model

        # Print key coefficient
        beta3 = model.params.get("post:construction", np.nan)
        se3 = model.bse.get("post:construction", np.nan)
        p3 = model.pvalues.get("post:construction", np.nan)
        stars = "***" if p3 < 0.01 else "**" if p3 < 0.05 else "*" if p3 < 0.1 else ""
        print(f"  {meta['label']:25s}: b3 = {beta3:+.4f}{stars}  (SE={se3:.4f}, p={p3:.4f})")

    format_regression_table(
        {OUTCOMES[k]["label"]: models[k] for k in OUTCOMES},
        list(OUTCOMES.keys()),
        os.path.join(outdir, "did_results.csv"),
    )
    return models


# ── Event Study (Equation 4) ──────────────────────────────────────────────

def run_event_study(df: pd.DataFrame, outdir: str, figdir: str):
    """
    Y_{i,p,t} = a + sum_k b_k * 1[Month=k] * Construction + g*X + province_FE + month_FE + e
    Reference period: k = -1 (December 2023)
    """
    print("\n═══ Event Study (Eq. 4) ═══")
    sample = did_sample(df)

    # Relative month: k=0 is Jan 2024
    reform_month_num = (REFORM_DATE.year - PLATFORM_START.year) * 12 + \
                       REFORM_DATE.month - PLATFORM_START.month
    sample["rel_month"] = sample["month_num"] - reform_month_num

    # Drop reference period (k = -1, i.e. Dec 2023)
    sample["rel_month_str"] = sample["rel_month"].astype(str)
    sample_es = sample[sample["rel_month"] != -1].copy()

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for idx, (outcome, meta) in enumerate(OUTCOMES.items()):
        formula = (
            f"{outcome} ~ C(rel_month_str):construction + log_price "
            f"+ C(province)"
        )
        try:
            model = cluster_ols(formula,
                                sample_es.dropna(subset=[outcome, "log_price", "province"]))
        except Exception as e:
            print(f"  {meta['label']}: Event study failed ({e})")
            continue

        # Extract event-study coefficients
        coefs = []
        for k in sorted(sample["rel_month"].unique()):
            if k == -1:
                coefs.append({"k": k, "beta": 0, "se": 0, "ci_lo": 0, "ci_hi": 0})
                continue
            # Try to find the matching parameter
            matching = [p for p in model.params.index if str(int(k)) in p and "construction" in p]
            if matching:
                pname = matching[0]
                b = model.params[pname]
                s = model.bse[pname]
                coefs.append({"k": k, "beta": b, "se": s,
                              "ci_lo": b - 1.96*s, "ci_hi": b + 1.96*s})

        if not coefs:
            print(f"  {meta['label']}: No event-study coefficients extracted")
            continue

        cdf = pd.DataFrame(coefs)
        cdf.to_csv(
            os.path.join(outdir, f"event_study_{outcome}.csv"), index=False
        )

        # Plot
        ax = axes[idx]
        ax.fill_between(cdf["k"], cdf["ci_lo"], cdf["ci_hi"],
                        alpha=0.2, color="steelblue")
        ax.plot(cdf["k"], cdf["beta"], "o-", color="steelblue", markersize=3)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.axvline(-0.5, color="red", linewidth=0.8, linestyle="--", label="Reform")
        ax.set_xlabel("Months Relative to Reform")
        ax.set_ylabel(f"Coefficient ({meta['label']})")
        ax.set_title(meta["label"])
        ax.legend(fontsize=8)

    plt.tight_layout()
    figpath = os.path.join(figdir, "event_study.pdf")
    plt.savefig(figpath, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {figpath}")


# ── ITS Regression (Equation 5) ───────────────────────────────────────────

def run_its(df: pd.DataFrame, outdir: str):
    """
    Y_{i,p,t} = a + b1*Time + b2*Post + b3*(Time x Post) + g*X + province_FE + e
    No month-year FE (by design -- see footnote in Section 6.3)
    """
    print("\n═══ ITS Regressions (Eq. 5) ═══")
    sample = its_sample(df)

    models = {}
    for outcome, meta in OUTCOMES.items():
        formula = (
            f"{outcome} ~ month_num * post + log_price + C(province)"
        )
        model = cluster_ols(formula,
                            sample.dropna(subset=[outcome, "log_price", "province"]))
        models[outcome] = model

        b2 = model.params.get("post", np.nan)
        b3 = model.params.get("month_num:post", np.nan)
        p2 = model.pvalues.get("post", np.nan)
        p3 = model.pvalues.get("month_num:post", np.nan)
        s2 = "***" if p2 < 0.01 else "**" if p2 < 0.05 else "*" if p2 < 0.1 else ""
        s3 = "***" if p3 < 0.01 else "**" if p3 < 0.05 else "*" if p3 < 0.1 else ""
        print(f"  {meta['label']:25s}: Level shift b2={b2:+.4f}{s2}, "
              f"Trend change b3={b3:+.4f}{s3}")

    format_regression_table(
        {OUTCOMES[k]["label"]: models[k] for k in OUTCOMES},
        list(OUTCOMES.keys()),
        os.path.join(outdir, "its_results.csv"),
    )
    return models


# ── Robustness Checks ─────────────────────────────────────────────────────

def run_placebo(df: pd.DataFrame, outdir: str):
    """Placebo tests: fake reform dates using pre-period data only."""
    print("\n═══ Placebo Tests ═══")
    pre_data = df[df["post"] == 0].copy()

    for placebo_date in PLACEBO_DATES:
        pre_data["post_placebo"] = (pre_data["date"] >= placebo_date).astype(int)
        sample = did_sample(pre_data)
        sample["ym_str"] = sample["year_month"].astype(str)

        print(f"\n  Placebo date: {placebo_date.strftime('%Y-%m-%d')}")
        for outcome, meta in OUTCOMES.items():
            formula = (
                f"{outcome} ~ post_placebo * construction + log_price "
                f"+ C(province) + C(ym_str)"
            )
            try:
                model = cluster_ols(formula,
                                    sample.dropna(subset=[outcome, "log_price", "province"]))
                b3 = model.params.get("post_placebo:construction", np.nan)
                p3 = model.pvalues.get("post_placebo:construction", np.nan)
                sig = "SIG" if p3 < 0.05 else "n.s."
                print(f"    {meta['label']:25s}: b3={b3:+.4f} (p={p3:.3f}) [{sig}]")
            except Exception as e:
                print(f"    {meta['label']:25s}: Failed ({e})")


def run_donut(df: pd.DataFrame, outdir: str):
    """Donut specification: exclude +/-1 month around reform."""
    print("\n═══ Donut Specification ═══")
    reform_month_num = (REFORM_DATE.year - PLATFORM_START.year) * 12 + \
                       REFORM_DATE.month - PLATFORM_START.month

    donut_mask = ~df["month_num"].isin([
        reform_month_num - 1,  # Dec 2023
        reform_month_num,      # Jan 2024
    ])
    sample = did_sample(df[donut_mask])
    sample["ym_str"] = sample["year_month"].astype(str)

    for outcome, meta in OUTCOMES.items():
        formula = (
            f"{outcome} ~ post * construction + log_price "
            f"+ C(province) + C(ym_str)"
        )
        try:
            model = cluster_ols(formula,
                                sample.dropna(subset=[outcome, "log_price", "province"]))
            b3 = model.params.get("post:construction", np.nan)
            p3 = model.pvalues.get("post:construction", np.nan)
            stars = "***" if p3 < 0.01 else "**" if p3 < 0.05 else "*" if p3 < 0.1 else ""
            print(f"  {meta['label']:25s}: b3={b3:+.4f}{stars} (p={p3:.4f})")
        except Exception as e:
            print(f"  {meta['label']:25s}: Failed ({e})")


def run_alt_controls(df: pd.DataFrame, outdir: str):
    """Alternative control groups: goods-only and non-consulting-only."""
    print("\n═══ Alternative Control Groups ═══")

    for ctrl_name, ctrl_value in [
        ("Goods only", "Goods"),
        ("Non-consulting only", "Non-consulting"),
    ]:
        if "sector_detail" not in df.columns:
            print("  SKIPPED: sector_detail column not found.")
            break
        sub = df[
            df["construction"].astype(bool) |
            (df["sector_detail"] == ctrl_value)
        ].copy()
        sample = did_sample(sub)
        sample["ym_str"] = sample["year_month"].astype(str)

        print(f"\n  Control: {ctrl_name} (N={len(sample):,})")
        for outcome, meta in OUTCOMES.items():
            formula = (
                f"{outcome} ~ post * construction + log_price "
                f"+ C(province) + C(ym_str)"
            )
            try:
                model = cluster_ols(formula,
                                    sample.dropna(subset=[outcome, "log_price", "province"]))
                b3 = model.params.get("post:construction", np.nan)
                p3 = model.pvalues.get("post:construction", np.nan)
                stars = "***" if p3 < 0.01 else "**" if p3 < 0.05 else "*" if p3 < 0.1 else ""
                print(f"    {meta['label']:25s}: b3={b3:+.4f}{stars} (p={p3:.4f})")
            except Exception as e:
                print(f"    {meta['label']:25s}: Failed ({e})")


def run_bandwidth(df: pd.DataFrame, outdir: str):
    """Bandwidth sensitivity: vary window around reform."""
    print("\n═══ Bandwidth Sensitivity ═══")
    results = []

    for bw in BANDWIDTH_MONTHS:
        start = REFORM_DATE - pd.DateOffset(months=bw)
        end = REFORM_DATE + pd.DateOffset(months=bw)
        sub = df[(df["date"] >= start) & (df["date"] < end)].copy()
        sample = did_sample(sub)
        sample["ym_str"] = sample["year_month"].astype(str)

        print(f"\n  Window: +/-{bw} months (N={len(sample):,})")
        for outcome, meta in OUTCOMES.items():
            formula = (
                f"{outcome} ~ post * construction + log_price "
                f"+ C(province) + C(ym_str)"
            )
            try:
                model = cluster_ols(formula,
                                    sample.dropna(subset=[outcome, "log_price", "province"]))
                b3 = model.params.get("post:construction", np.nan)
                se3 = model.bse.get("post:construction", np.nan)
                p3 = model.pvalues.get("post:construction", np.nan)
                results.append({
                    "bandwidth": bw, "outcome": outcome,
                    "beta3": b3, "se": se3, "pval": p3, "n": int(model.nobs)
                })
                stars = "***" if p3 < 0.01 else "**" if p3 < 0.05 else "*" if p3 < 0.1 else ""
                print(f"    {meta['label']:25s}: b3={b3:+.4f}{stars} (p={p3:.4f})")
            except Exception as e:
                print(f"    {meta['label']:25s}: Failed ({e})")

    if results:
        pd.DataFrame(results).to_csv(
            os.path.join(outdir, "bandwidth_sensitivity.csv"), index=False
        )


# ── Visualization ──────────────────────────────────────────────────────────

def plot_parallel_trends(df: pd.DataFrame, figdir: str):
    """Visual parallel trends check: monthly means by group."""
    sample = did_sample(df)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for idx, (outcome, meta) in enumerate(OUTCOMES.items()):
        ax = axes[idx]
        for grp, label, color in [
            (1, "Construction (Treatment)", "steelblue"),
            (0, "Goods/Services (Control)", "coral"),
        ]:
            monthly = (
                sample[sample["construction"] == grp]
                .groupby("year_month")[outcome]
                .mean()
            )
            x = monthly.index.to_timestamp()
            ax.plot(x, monthly.values, "o-", label=label, color=color, markersize=3)

        ax.axvline(REFORM_DATE, color="red", linewidth=0.8, linestyle="--", label="Reform")
        ax.set_title(meta["label"])
        ax.set_xlabel("")
        ax.legend(fontsize=7)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
        ax.tick_params(axis="x", labelsize=7)

    plt.tight_layout()
    figpath = os.path.join(figdir, "parallel_trends.pdf")
    plt.savefig(figpath, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {figpath}")


def plot_its_trends(df: pd.DataFrame, figdir: str):
    """Monthly aggregate trends for ITS visual."""
    sample = its_sample(df)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for idx, (outcome, meta) in enumerate(OUTCOMES.items()):
        monthly = sample.groupby("year_month")[outcome].mean()
        x = monthly.index.to_timestamp()
        axes[idx].plot(x, monthly.values, "o-", color="steelblue", markersize=3)
        axes[idx].axvline(REFORM_DATE, color="red", linewidth=0.8,
                          linestyle="--", label="Reform")
        axes[idx].set_title(f"All Domestic Bids: {meta['label']}")
        axes[idx].legend(fontsize=8)
        axes[idx].xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
        axes[idx].tick_params(axis="x", labelsize=7)

    plt.tight_layout()
    figpath = os.path.join(figdir, "its_trends.pdf")
    plt.savefig(figpath, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {figpath}")


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Vietnam Procurement Reform Analysis")
    parser.add_argument("--data", required=True, help="Path to cleaned CSV")
    parser.add_argument("--outdir", default="tables", help="Output directory for tables")
    parser.add_argument("--figdir", default="figures", help="Output directory for figures")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(args.figdir, exist_ok=True)

    # ── Load ──
    df = load_and_clean(args.data)

    # ── Summary Stats ──
    summary_statistics(did_sample(df), args.outdir)

    # ── Main Regressions ──
    run_did(df, args.outdir)
    run_event_study(df, args.outdir, args.figdir)
    run_its(df, args.outdir)

    # ── Visualizations ──
    plot_parallel_trends(df, args.figdir)
    plot_its_trends(df, args.figdir)

    # ── Robustness ──
    run_placebo(df, args.outdir)
    run_donut(df, args.outdir)
    run_alt_controls(df, args.outdir)
    run_bandwidth(df, args.outdir)

    print("\n" + "="*60)
    print("Analysis complete. Check tables/ and figures/ for output.")
    print("="*60)


if __name__ == "__main__":
    main()
