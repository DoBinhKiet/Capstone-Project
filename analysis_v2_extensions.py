"""
=============================================================================
Analysis Pipeline v2 — New Extensions
=============================================================================
Add these functions to analysis_pipeline.py after the existing robustness
functions (after run_bandwidth, before the visualization section).

Also update main() to call the new functions.

Prerequisites:
  - For alt controls: re-scraped data with 'sector_detail' column
    containing 'Goods', 'Non-consulting', or 'Construction'
    (OR 'stratum' containing 'HH_' or 'PTV_')
  - For DDD: construction >5B data in the dataset (stratum 'XL_gt5B')
  - For PCI interaction: PCI data merged at province-year level
=============================================================================
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import os


# ── Helper: detect sector detail from stratum or sector_detail column ──────

def add_sector_detail(df):
    """
    Create 'sector_detail' column with values: 'Construction', 'Goods',
    'Non-consulting', 'Consulting', or 'Unknown'.
    
    Uses 'sector_detail' column if it exists (from v10 scraper).
    Otherwise infers from 'stratum' column.
    """
    if 'sector_detail' in df.columns and df['sector_detail'].notna().sum() > 0:
        return df
    
    df = df.copy()
    df['sector_detail'] = 'Unknown'
    
    if 'stratum' in df.columns:
        df.loc[df['stratum'].str.startswith('XL_', na=False), 'sector_detail'] = 'Construction'
        df.loc[df['stratum'].str.startswith('HH_le', na=False), 'sector_detail'] = 'Goods'
        df.loc[df['stratum'].str.startswith('PTV_le', na=False), 'sector_detail'] = 'Non-consulting'
        df.loc[df['stratum'].str.startswith('TV_', na=False), 'sector_detail'] = 'Consulting'
        # For the combined HH_PTV stratum, we can't distinguish — leave as Unknown
        df.loc[df['stratum'].str.startswith('HH_PTV_', na=False), 'sector_detail'] = 'Unknown'
    
    return df


# ── 1. Fixed Alternative Control Groups ────────────────────────────────────

def run_alt_controls_v2(df, outdir):
    """
    Alternative control groups using sector_detail column.
    Requires data scraped with separate HH and PTV strata.
    """
    from analysis_pipeline import OUTCOMES, did_sample, cluster_ols
    
    print("\n═══ Alternative Control Groups (v2) ═══")
    
    df = add_sector_detail(df)
    
    for ctrl_name, ctrl_value in [
        ("Goods only", "Goods"),
        ("Non-consulting only", "Non-consulting"),
    ]:
        # Keep all construction + only the specified control type
        sub = df[
            (df['construction'].astype(bool)) |
            (df['sector_detail'] == ctrl_value)
        ].copy()
        
        # Check we have both treatment and control
        n_treat = sub['construction'].sum()
        n_ctrl = (~sub['construction'].astype(bool)).sum()
        
        if n_ctrl == 0:
            print(f"\n  Control: {ctrl_name} — SKIPPED (no {ctrl_value} bids in data)")
            print(f"    This requires re-scraping with separate HH and PTV strata.")
            continue
        
        # Apply DiD sample filter (small bids, non-consulting excluded for goods-only)
        sample = sub[(sub['small_bid'] == 1)].copy()
        sample['ym_str'] = sample['year_month'].astype(str)
        
        print(f"\n  Control: {ctrl_name} (N={len(sample):,}, "
              f"treatment={sample['construction'].sum():,}, "
              f"control={(~sample['construction'].astype(bool)).sum():,})")
        
        for outcome, meta in OUTCOMES.items():
            formula = (
                f"{outcome} ~ post * construction + log_price "
                f"+ C(province) + C(ym_str)"
            )
            try:
                model = cluster_ols(formula,
                    sample.dropna(subset=[outcome, 'log_price', 'province']))
                b3 = model.params.get('post:construction', np.nan)
                p3 = model.pvalues.get('post:construction', np.nan)
                stars = "***" if p3 < 0.01 else "**" if p3 < 0.05 else "*" if p3 < 0.1 else ""
                print(f"    {meta['label']:25s}: b3={b3:+.4f}{stars} "
                      f"(p={p3:.4f}, N={int(model.nobs)})")
            except Exception as e:
                print(f"    {meta['label']:25s}: Failed ({e})")


# ── 2. Triple-Difference (DDD) ─────────────────────────────────────────────

def run_ddd(df, outdir):
    """
    DDD: Post × Construction × Small
    
    Uses construction bids of ALL sizes:
      - Treatment: Construction ≤5B (subject to set-aside)
      - Within-sector control: Construction >5B (NOT subject to set-aside)
      - Cross-sector control: Goods/services ≤5B (not construction)
    
    The triple interaction isolates the set-aside effect from any
    construction-specific trends (e.g., differential anti-corruption enforcement).
    """
    from analysis_pipeline import OUTCOMES, cluster_ols
    
    print("\n═══ Triple-Difference (DDD) ═══")
    
    # Need both small and large construction + small non-construction
    # Check if we have >5B construction data
    has_large_xl = ((df['construction'] == 1) & (df['small_bid'] == 0)).sum()
    if has_large_xl == 0:
        print("  SKIPPED: No construction >5B bids in dataset.")
        print("  Re-scrape XL_gt5B stratum to enable DDD.")
        return
    
    # Sample: all construction (any size) + small non-construction
    sample = df[
        (df['construction'] == 1) |  # all construction
        ((df['construction'] == 0) & (df['small_bid'] == 1) & (df['consulting'] == 0))
    ].copy()
    
    sample['ym_str'] = sample['year_month'].astype(str)
    
    n_treat = ((sample['construction'] == 1) & (sample['small_bid'] == 1)).sum()
    n_ctrl_within = ((sample['construction'] == 1) & (sample['small_bid'] == 0)).sum()
    n_ctrl_cross = ((sample['construction'] == 0)).sum()
    
    print(f"  DDD sample: {len(sample):,} obs")
    print(f"    Treatment (Construction ≤5B): {n_treat:,}")
    print(f"    Within-sector control (Construction >5B): {n_ctrl_within:,}")
    print(f"    Cross-sector control (Non-construction ≤5B): {n_ctrl_cross:,}")
    
    for outcome, meta in OUTCOMES.items():
        # Full triple interaction
        formula = (
            f"{outcome} ~ post * construction * small_bid + log_price "
            f"+ C(province) + C(ym_str)"
        )
        try:
            model = cluster_ols(formula,
                sample.dropna(subset=[outcome, 'log_price', 'province']))
            
            # The triple interaction is the DDD estimator
            ddd_key = 'post:construction:small_bid'
            b_ddd = model.params.get(ddd_key, np.nan)
            p_ddd = model.pvalues.get(ddd_key, np.nan)
            stars = "***" if p_ddd < 0.01 else "**" if p_ddd < 0.05 else "*" if p_ddd < 0.1 else ""
            print(f"  {meta['label']:25s}: DDD={b_ddd:+.4f}{stars} "
                  f"(p={p_ddd:.4f}, N={int(model.nobs)})")
        except Exception as e:
            print(f"  {meta['label']:25s}: Failed ({e})")


# ── 3. PCI Interaction (Heterogeneous Treatment Effects) ───────────────────

def run_pci_interaction(df, outdir, pci_path=None):
    """
    Interact treatment with province-level governance quality.
    
    Post × Construction × PCI_corruption
    
    Tests: does the set-aside work better in well-governed provinces?
    
    PCI data should be a CSV with columns: province, year, pci_corruption
    (the informal charges sub-index, higher = less corruption).
    """
    from analysis_pipeline import OUTCOMES, did_sample, cluster_ols
    
    print("\n═══ PCI Interaction (Heterogeneous Effects) ═══")
    
    if pci_path is None or not os.path.exists(pci_path):
        print("  SKIPPED: PCI data file not found.")
        print(f"  Provide --pci flag with path to PCI CSV.")
        print(f"  Expected columns: province, year, pci_corruption")
        return
    
    # Load PCI
    pci = pd.read_csv(pci_path)
    required_cols = ['province', 'year', 'pci_corruption']
    missing = [c for c in required_cols if c not in pci.columns]
    if missing:
        print(f"  ERROR: PCI file missing columns: {missing}")
        return
    
    # Merge
    sample = did_sample(df)
    sample['year'] = sample['date'].dt.year
    sample = sample.merge(pci[required_cols], on=['province', 'year'], how='left')
    
    matched = sample['pci_corruption'].notna().sum()
    total = len(sample)
    print(f"  PCI merge: {matched:,}/{total:,} observations matched ({100*matched/total:.1f}%)")
    
    if matched < total * 0.5:
        print("  WARNING: Less than 50% matched. Check province name consistency.")
    
    sample['ym_str'] = sample['year_month'].astype(str)
    
    # Standardize PCI for interpretability
    sample['pci_z'] = (
        (sample['pci_corruption'] - sample['pci_corruption'].mean()) /
        sample['pci_corruption'].std()
    )
    
    for outcome, meta in OUTCOMES.items():
        formula = (
            f"{outcome} ~ post * construction * pci_z + log_price "
            f"+ C(province) + C(ym_str)"
        )
        try:
            model = cluster_ols(formula,
                sample.dropna(subset=[outcome, 'log_price', 'province', 'pci_z']))
            
            # Triple interaction: does treatment effect vary with governance?
            key = 'post:construction:pci_z'
            b = model.params.get(key, np.nan)
            p = model.pvalues.get(key, np.nan)
            
            # Also report the base treatment effect
            b3 = model.params.get('post:construction', np.nan)
            p3 = model.pvalues.get('post:construction', np.nan)
            
            stars_het = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
            stars_b3 = "***" if p3 < 0.01 else "**" if p3 < 0.05 else "*" if p3 < 0.1 else ""
            
            print(f"  {meta['label']:25s}: b3={b3:+.4f}{stars_b3}, "
                  f"b3×PCI={b:+.4f}{stars_het} (p={p:.4f}, N={int(model.nobs)})")
        except Exception as e:
            print(f"  {meta['label']:25s}: Failed ({e})")


# ── 4. Time-Varying Treatment Effect ──────────────────────────────────────

def run_time_varying(df, outdir):
    """
    Post × Construction × MonthsSinceReform
    
    Allows the treatment effect to grow or fade over time.
    b3 = initial effect at reform date
    b4 = monthly change in effect (positive = growing, negative = fading)
    """
    from analysis_pipeline import OUTCOMES, did_sample, cluster_ols, REFORM_DATE
    
    print("\n═══ Time-Varying Treatment Effect ═══")
    
    sample = did_sample(df)
    
    # Months since reform (0 for Jan 2024, 1 for Feb 2024, etc.)
    # Negative for pre-period but those are multiplied by post=0 so they drop out
    sample['months_since'] = (
        (sample['date'].dt.year - REFORM_DATE.year) * 12 +
        (sample['date'].dt.month - REFORM_DATE.month)
    )
    # Only positive values matter (post-period)
    sample['months_post'] = sample['months_since'].clip(lower=0)
    
    sample['ym_str'] = sample['year_month'].astype(str)
    
    for outcome, meta in OUTCOMES.items():
        formula = (
            f"{outcome} ~ post * construction + post:construction:months_post "
            f"+ log_price + C(province) + C(ym_str)"
        )
        try:
            model = cluster_ols(formula,
                sample.dropna(subset=[outcome, 'log_price', 'province']))
            
            b3 = model.params.get('post:construction', np.nan)
            p3 = model.pvalues.get('post:construction', np.nan)
            
            trend_key = 'post:construction:months_post'
            b4 = model.params.get(trend_key, np.nan)
            p4 = model.pvalues.get(trend_key, np.nan)
            
            stars3 = "***" if p3 < 0.01 else "**" if p3 < 0.05 else "*" if p3 < 0.1 else ""
            stars4 = "***" if p4 < 0.01 else "**" if p4 < 0.05 else "*" if p4 < 0.1 else ""
            
            print(f"  {meta['label']:25s}: initial={b3:+.4f}{stars3} (p={p3:.4f}), "
                  f"trend={b4:+.5f}{stars4} (p={p4:.4f})")
        except Exception as e:
            print(f"  {meta['label']:25s}: Failed ({e})")


# ── 5. No-FE Robustness (Full Sample) ─────────────────────────────────────

def run_no_fe(df, outdir):
    """
    Run DiD without province FE to use full sample.
    Tests whether the result is driven by the province subsample.
    """
    from analysis_pipeline import OUTCOMES, REFORM_DATE, THRESHOLD_VND
    
    print("\n═══ No Province FE (Full Sample) ═══")
    
    # Build sample without requiring province
    sample = df[
        (df['small_bid'] == 1) &
        (df['consulting'] == 0)
    ].copy()
    
    sample['ym_str'] = sample['year_month'].astype(str)
    
    print(f"  Full sample: {len(sample):,} obs "
          f"(treatment={sample['construction'].sum():,}, "
          f"control={(~sample['construction'].astype(bool)).sum():,})")
    
    for outcome, meta in OUTCOMES.items():
        formula = (
            f"{outcome} ~ post * construction + log_price + C(ym_str)"
        )
        try:
            sub = sample.dropna(subset=[outcome, 'log_price'])
            model = smf.ols(formula, data=sub).fit(cov_type='HC1')
            
            b3 = model.params.get('post:construction', np.nan)
            p3 = model.pvalues.get('post:construction', np.nan)
            stars = "***" if p3 < 0.01 else "**" if p3 < 0.05 else "*" if p3 < 0.1 else ""
            
            print(f"  {meta['label']:25s}: b3={b3:+.4f}{stars} "
                  f"(p={p3:.4f}, N={int(model.nobs)}, R2={model.rsquared:.4f})")
        except Exception as e:
            print(f"  {meta['label']:25s}: Failed ({e})")


# ── How to integrate into main() ──────────────────────────────────────────
#
# Add these lines to the main() function in analysis_pipeline.py,
# after the existing robustness checks:
#
#   # ── New Extensions ──
#   run_alt_controls_v2(df, args.outdir)
#   run_ddd(df, args.outdir)
#   run_time_varying(df, args.outdir)
#   run_no_fe(df, args.outdir)
#
#   # Only if PCI data is available:
#   # parser.add_argument("--pci", default=None, help="Path to PCI CSV")
#   # run_pci_interaction(df, args.outdir, pci_path=args.pci)
