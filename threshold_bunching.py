import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA = r"C:\Users\KIETLINH\Downloads\scraper_v10\analysis_ready_v10.csv"
FIGDIR = r"C:\Users\KIETLINH\Downloads\scraper_v10\figures"
os.makedirs(FIGDIR, exist_ok=True)

THRESHOLD = 5_000_000_000   # 5B VND
WINDOW_LOW = 3_000_000_000  # 3B VND
WINDOW_HIGH = 7_000_000_000 # 7B VND
BIN_WIDTH = 100_000_000     # 100M VND -> 40 bins
DONUT = 200_000_000         # ±200M around cutoff for the bunching statistic

# ---- Load and filter ----
df = pd.read_csv(DATA, parse_dates=["award_date"])
df["construction"] = (df["sector"] == "Construction").astype(int)
df["consulting"] = df["sector"].astype(str).str.contains("Consulting|consulting", na=False).astype(int)
df["post"] = (df["award_date"] >= "2024-01-01").astype(int)

cons = df[(df["construction"] == 1)
          & (df["consulting"] == 0)
          & df["package_price"].between(WINDOW_LOW, WINDOW_HIGH)
          & df["award_date"].notna()].copy()

print(f"Construction bids in [{WINDOW_LOW/1e9:.0f}B, {WINDOW_HIGH/1e9:.0f}B]: {len(cons)}")
print(f"  Pre-reform:  {(cons['post']==0).sum()}")
print(f"  Post-reform: {(cons['post']==1).sum()}")

# ---- Bin counts ----
bins = np.arange(WINDOW_LOW, WINDOW_HIGH + BIN_WIDTH, BIN_WIDTH)
centers = (bins[:-1] + bins[1:]) / 2

pre_counts, _ = np.histogram(cons.loc[cons["post"]==0, "package_price"], bins=bins)
post_counts, _ = np.histogram(cons.loc[cons["post"]==1, "package_price"], bins=bins)

pre_dens = pre_counts / pre_counts.sum() if pre_counts.sum() > 0 else pre_counts
post_dens = post_counts / post_counts.sum() if post_counts.sum() > 0 else post_counts
diff_dens = post_dens - pre_dens

# ---- Bunching statistic: post excess just below the cutoff vs pre baseline ----
left_donut = (centers <= THRESHOLD) & (centers > THRESHOLD - DONUT)
right_donut = (centers > THRESHOLD) & (centers <= THRESHOLD + DONUT)

actual_left_post = post_dens[left_donut].sum()
actual_left_pre  = pre_dens[left_donut].sum()
actual_right_post = post_dens[right_donut].sum()
actual_right_pre  = pre_dens[right_donut].sum()

excess_left  = actual_left_post  - actual_left_pre
excess_right = actual_right_post - actual_right_pre

print(f"\nBunching window: ±{DONUT/1e9:.1f}B around 5.0B")
print(f"  Mass just BELOW 5B  -- pre: {actual_left_pre:.4f}  post: {actual_left_post:.4f}  diff: {excess_left:+.4f}")
print(f"  Mass just ABOVE 5B  -- pre: {actual_right_pre:.4f}  post: {actual_right_post:.4f}  diff: {excess_right:+.4f}")
print(f"\nInterpretation:")
print(f"  diff>0 below + diff<0 above => bunching downward to access set-aside")
print(f"  diff<0 below + diff>0 above => bunching upward to evade set-aside")
print(f"  both diffs ~ 0              => no strategic threshold response")

# ---- Plot ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharex=True)

axes[0].bar(centers/1e9, pre_dens, width=BIN_WIDTH/1e9*0.9,
            color="steelblue", alpha=0.75, edgecolor="white", linewidth=0.4)
axes[0].axvline(5.0, color="red", linestyle="--", linewidth=1.2, label="5B VND cutoff")
axes[0].set_title("Pre-reform (before Jan 2024)")
axes[0].set_xlabel("Package price (billion VND)")
axes[0].set_ylabel("Density")
axes[0].legend(loc="upper right", fontsize=9)

axes[1].bar(centers/1e9, post_dens, width=BIN_WIDTH/1e9*0.9,
            color="darkorange", alpha=0.75, edgecolor="white", linewidth=0.4)
axes[1].axvline(5.0, color="red", linestyle="--", linewidth=1.2, label="5B VND cutoff")
axes[1].set_title("Post-reform (Jan 2024 onward)")
axes[1].set_xlabel("Package price (billion VND)")
axes[1].legend(loc="upper right", fontsize=9)

colors = ["seagreen" if d >= 0 else "firebrick" for d in diff_dens]
axes[2].bar(centers/1e9, diff_dens, width=BIN_WIDTH/1e9*0.9,
            color=colors, alpha=0.8, edgecolor="white", linewidth=0.4)
axes[2].axvline(5.0, color="red", linestyle="--", linewidth=1.2, label="5B VND cutoff")
axes[2].axhline(0, color="black", linewidth=0.6)
axes[2].set_title("Post − Pre (density change)")
axes[2].set_xlabel("Package price (billion VND)")
axes[2].legend(loc="upper right", fontsize=9)

plt.tight_layout()
out = os.path.join(FIGDIR, "threshold_bunching.pdf")
plt.savefig(out, dpi=300, bbox_inches="tight")
plt.close()
print(f"\nSaved: {out}")