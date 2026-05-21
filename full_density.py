python full_density.pyimport os, numpy as np, pandas as pd, matplotlib.pyplot as plt

DATA = r"C:\Users\KIETLINH\Downloads\scraper_v10\analysis_ready_v10.csv"
FIGDIR = r"C:\Users\KIETLINH\Downloads\scraper_v10\figures"
os.makedirs(FIGDIR, exist_ok=True)

df = pd.read_csv(DATA, parse_dates=["award_date"])
df["construction"] = (df["sector"] == "Construction").astype(int)
df["consulting"] = df["sector"].astype(str).str.contains("Consulting|consulting", na=False).astype(int)
df["post"] = (df["award_date"] >= "2024-01-01").astype(int)

cons = df[(df["construction"]==1) & (df["consulting"]==0)
          & df["package_price"].between(5e8, 5e10) & df["award_date"].notna()].copy()
cons["log_price"] = np.log10(cons["package_price"])

print(f"N construction in [0.5B, 50B]: {len(cons)}")
print(f"  Pre:  {(cons['post']==0).sum()}  median={cons.loc[cons['post']==0,'package_price'].median()/1e9:.2f}B  mean={cons.loc[cons['post']==0,'package_price'].mean()/1e9:.2f}B")
print(f"  Post: {(cons['post']==1).sum()}  median={cons.loc[cons['post']==1,'package_price'].median()/1e9:.2f}B  mean={cons.loc[cons['post']==1,'package_price'].mean()/1e9:.2f}B")

# Bin in log10 space (50 bins from 0.5B = 8.7 to 50B = 10.7)
bins = np.linspace(np.log10(5e8), np.log10(5e10), 51)
centers = (bins[:-1] + bins[1:]) / 2
pre_c, _ = np.histogram(cons.loc[cons["post"]==0, "log_price"], bins=bins)
post_c, _ = np.histogram(cons.loc[cons["post"]==1, "log_price"], bins=bins)
pre_d = pre_c / pre_c.sum(); post_d = post_c / post_c.sum(); diff = post_d - pre_d

# Mass in three bands
def band(lo, hi, d):
    m = (10**centers >= lo) & (10**centers < hi)
    return d[m].sum()
print(f"\nMass by band (pre / post / diff):")
for lo, hi, lbl in [(5e8,2e9,"0.5B-2B"), (2e9,5e9,"2B-5B"), (5e9,1e10,"5B-10B"), (1e10,5e10,"10B-50B")]:
    print(f"  {lbl:10s}: {band(lo,hi,pre_d):.4f}  {band(lo,hi,post_d):.4f}  {band(lo,hi,post_d)-band(lo,hi,pre_d):+.4f}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), sharex=True)
xticks_vnd = [0.5, 1, 2, 5, 10, 20, 50]
for a in ax:
    a.set_xticks([np.log10(x*1e9) for x in xticks_vnd])
    a.set_xticklabels([f"{x}B" for x in xticks_vnd])
    a.axvline(np.log10(5e9), color="red", linestyle="--", linewidth=1.2, label="5B cutoff")
    a.set_xlabel("Package price (log scale)")

ax[0].bar(centers, pre_d, width=(bins[1]-bins[0])*0.9, color="steelblue", alpha=0.75, edgecolor="white", linewidth=0.3)
ax[0].set_title("Pre-reform"); ax[0].set_ylabel("Density"); ax[0].legend(fontsize=9)
ax[1].bar(centers, post_d, width=(bins[1]-bins[0])*0.9, color="darkorange", alpha=0.75, edgecolor="white", linewidth=0.3)
ax[1].set_title("Post-reform"); ax[1].legend(fontsize=9)
colors = ["seagreen" if d>=0 else "firebrick" for d in diff]
ax[2].bar(centers, diff, width=(bins[1]-bins[0])*0.9, color=colors, alpha=0.8, edgecolor="white", linewidth=0.3)
ax[2].axhline(0, color="black", linewidth=0.6)
ax[2].set_title("Post − Pre"); ax[2].legend(fontsize=9)

plt.tight_layout()
out = os.path.join(FIGDIR, "full_density.pdf")
plt.savefig(out, dpi=300, bbox_inches="tight"); plt.close()
print(f"\nSaved: {out}")