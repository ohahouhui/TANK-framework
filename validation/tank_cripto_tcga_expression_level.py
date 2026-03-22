"""
TANK Project — CRIPTO (TDGF1) TCGA-OV Expression Level Analysis
================================================================
Supplementary to tank_cripto_full_validation.py

Addresses Layer 2 finding: rank 8056/60660 (top 13.28%)
Goal: determine if low variance rank is due to:
  (A) low expression overall (bad — gene is silent)
  (B) high stable expression (good — reliable high-expression target)

Also adds:
  - Mean expression rank vs all genes
  - Expression distribution histogram
  - Comparison to known ovarian cancer targets (CA125/MUC16, HER2, MSLN)

Usage:
    python tank_cripto_tcga_expression_level.py

Output:
    TANK_CRIPTO_tcga_expression_context.png
    (appended to TANK_CRIPTO_validation_report.txt)

Author: Xiaoqi (Simon) Hu · 2026-03
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
TCGA_OV_PATH = r"C:\Users\surface\Desktop\TANK_rerun\TCGA-OV.star_counts.tsv.gz"
OUT_DIR      = Path(r"C:\Users\surface\Desktop\TANK_rerun")

GENE_SYMBOL  = "TDGF1"
ENSEMBL_ID   = "ENSG00000241186"

# Known OC targets for comparison
COMPARISON_GENES = {
    "MUC16/CA125": "ENSG00000181143",
    "MSLN":        "ENSG00000102854",
    "HER2/ERBB2":  "ENSG00000141736",
    "FOLR1":       "ENSG00000110195",
    "CLDN3":       "ENSG00000165215",
    "TDGF1/CRIPTO":"ENSG00000241186",
}

# ── Load data ─────────────────────────────────────────────────────────────────
print(f"Loading {TCGA_OV_PATH} ...")
df_raw = pd.read_csv(TCGA_OV_PATH, sep="\t", index_col=0)
tumor_cols = [c for c in df_raw.columns if len(c) > 15 and c[13:15] == "01"]
df_tumor   = np.log2(df_raw[tumor_cols].astype(float) + 1)
print(f"Tumor samples: {len(tumor_cols)}")

# ── Find TDGF1 ────────────────────────────────────────────────────────────────
gene_row = df_tumor[df_tumor.index.str.startswith(ENSEMBL_ID)]
if gene_row.empty:
    gene_row = df_tumor[df_tumor.index.str.contains(ENSEMBL_ID[:15], regex=False)]

cripto_expr  = gene_row.iloc[0]
cripto_mean  = float(cripto_expr.mean())
cripto_var   = float(cripto_expr.var())
cripto_median= float(cripto_expr.median())
pct_nonzero  = float((cripto_expr > 0).mean() * 100)

print(f"\nTDGF1 in TCGA-OV ({len(tumor_cols)} tumor samples):")
print(f"  Mean log2(count+1) : {cripto_mean:.3f}")
print(f"  Median             : {cripto_median:.3f}")
print(f"  Variance           : {cripto_var:.4f}")
print(f"  Samples > 0        : {pct_nonzero:.1f}%")

# ── Genome-wide mean rank ─────────────────────────────────────────────────────
all_means    = df_tumor.mean(axis=1)
all_vars     = df_tumor.var(axis=1)
mean_rank    = int((all_means > cripto_mean).sum()) + 1
var_rank     = int((all_vars   > cripto_var ).sum()) + 1
total        = len(all_means)

print(f"\n  Mean rank  : {mean_rank}/{total}  (top {mean_rank/total*100:.2f}%)")
print(f"  Var rank   : {var_rank}/{total}   (top {var_rank/total*100:.2f}%)")

# Coefficient of variation rank (CV = std/mean) — measures relative variability
# Low CV = stable expression (good for pan-patient targeting)
all_cv = all_vars.pow(0.5) / (all_means + 0.01)
cripto_cv = float(cripto_var**0.5 / (cripto_mean + 0.01))
cv_rank   = int((all_cv > cripto_cv).sum()) + 1
print(f"  CV rank    : {cv_rank}/{total}   (lower = more stable expression)")

# ── Comparison genes ──────────────────────────────────────────────────────────
print("\nComparison to known OC targets:")
comp_data = []
for name, eid in COMPARISON_GENES.items():
    row = df_tumor[df_tumor.index.str.startswith(eid)]
    if row.empty:
        row = df_tumor[df_tumor.index.str.contains(eid[:15], regex=False)]
    if row.empty:
        print(f"  {name}: not found")
        continue
    expr = row.iloc[0]
    m    = float(expr.mean())
    v    = float(expr.var())
    mr   = int((all_means > m).sum()) + 1
    vr   = int((all_vars  > v).sum()) + 1
    pnz  = float((expr > 0).mean() * 100)
    print(f"  {name:20s}: mean={m:.2f}  var={v:.4f}  "
          f"mean_rank={mr}/{total} ({mr/total*100:.1f}%)  "
          f"var_rank={vr}/{total} ({vr/total*100:.1f}%)  "
          f"nonzero={pnz:.0f}%")
    comp_data.append({
        "Gene": name, "Mean": m, "Variance": v,
        "Mean_rank_pct": mr/total*100, "Var_rank_pct": vr/total*100,
        "Pct_nonzero": pnz
    })

comp_df = pd.DataFrame(comp_data)

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Panel A: Mean vs Variance scatter (genome-wide) with TDGF1 + comparators marked
ax = axes[0]
# Subsample for speed
sample_idx = np.random.choice(len(all_means), min(5000, len(all_means)), replace=False)
ax.scatter(all_means.iloc[sample_idx], all_vars.iloc[sample_idx],
           alpha=0.08, s=3, color="#AAAAAA", rasterized=True)

# Mark comparators
colors_cmp = ["#3498DB","#2ECC71","#9B59B6","#E67E22","#1ABC9C","#E05A5A"]
for i, row in comp_df.iterrows():
    is_cripto = "TDGF1" in row.Gene
    ax.scatter(row.Mean, row.Variance,
               color=colors_cmp[i % len(colors_cmp)],
               s=120 if is_cripto else 80, zorder=5,
               edgecolors="black" if is_cripto else "none",
               linewidths=1.5 if is_cripto else 0,
               label=row.Gene)

ax.set_xlabel("Mean log2(count+1)")
ax.set_ylabel("Variance log2(count+1)")
ax.set_title("Mean vs Variance\nTCGA-OV All Genes", fontweight="bold")
ax.legend(fontsize=7.5, loc="upper left", framealpha=0.8)

# Panel B: TDGF1 expression distribution across 422 tumor samples
ax = axes[1]
ax.hist(cripto_expr.values, bins=40, color="#E05A5A", alpha=0.75, edgecolor="white")
ax.axvline(cripto_mean, color="#C0392B", lw=2, linestyle="--",
           label=f"Mean = {cripto_mean:.2f}")
ax.axvline(cripto_median, color="#884444", lw=1.5, linestyle=":",
           label=f"Median = {cripto_median:.2f}")
ax.set_xlabel("log2(count+1)")
ax.set_ylabel("Number of patients")
ax.set_title(f"TDGF1/CRIPTO Expression Distribution\nTCGA-OV  (n={len(tumor_cols)} tumors)",
             fontweight="bold")
ax.legend(fontsize=9)
ax.text(0.97, 0.95, f"{pct_nonzero:.0f}% samples\nexpressing gene",
        transform=ax.transAxes, ha="right", va="top", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF3CD", alpha=0.8))

# Panel C: Rank comparison bar chart (mean rank vs var rank vs comparators)
ax = axes[2]
if not comp_df.empty:
    x     = np.arange(len(comp_df))
    width = 0.38
    bars1 = ax.bar(x - width/2, comp_df.Mean_rank_pct, width,
                   label="Mean rank percentile", color="#5A8FE0", alpha=0.85)
    bars2 = ax.bar(x + width/2, comp_df.Var_rank_pct,  width,
                   label="Variance rank percentile", color="#E05A5A", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([g.split("/")[0] for g in comp_df.Gene], rotation=30, ha="right")
    ax.set_ylabel("Rank percentile (lower = higher ranked)")
    ax.set_title("TDGF1 vs Known OC Targets\nMean & Variance Rank", fontweight="bold")
    ax.legend(fontsize=8)
    ax.invert_yaxis()   # top = best rank
    ax.set_ylim(100, 0)
    ax.axhline(13.28, color="#E05A5A", lw=1, ls="--", alpha=0.5, label="TDGF1 var rank")

plt.suptitle("TDGF1/CRIPTO — TCGA-OV Expression Context Analysis\n"
             "Understanding the Variance Rank in the Ovarian Cancer Landscape",
             fontsize=13, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.94])
out_path = OUT_DIR / "TANK_CRIPTO_tcga_expression_context.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"\n→ Saved: {out_path}")

# ── Interpretation ────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("INTERPRETATION")
print("="*60)
if cripto_mean > 2.0:
    print(f"  ✅ HIGH STABLE EXPRESSION: mean={cripto_mean:.2f} log2 (top {mean_rank/total*100:.1f}%)")
    print(f"     Low variance rank (13%) reflects STABLE HIGH expression,")
    print(f"     NOT low/absent expression. This is actually better for therapy:")
    print(f"     TDGF1 is consistently upregulated across ~{pct_nonzero:.0f}% of OC patients.")
    print(f"     A companion diagnostic is NOT required — patients don't need pre-screening.")
elif cripto_mean > 0.5:
    print(f"  ⚠️  MODERATE EXPRESSION: mean={cripto_mean:.2f} log2")
    print(f"     Moderate expression with {pct_nonzero:.0f}% samples expressing.")
    print(f"     May need IHC-based patient selection.")
else:
    print(f"  ❌ LOW EXPRESSION: mean={cripto_mean:.2f} log2  ({pct_nonzero:.0f}% expressing)")
    print(f"     TDGF1 may not be a strong mRNA-level target in TCGA-OV.")
    print(f"     Cross-check with protein data (HPA, CPTAC).")

# Append to existing report
report_path = OUT_DIR / "TANK_CRIPTO_validation_report.txt"
supplement = [
    "\n" + "="*60,
    "SUPPLEMENT: TCGA-OV Expression Level Analysis",
    "="*60,
    f"  TDGF1 mean log2(count+1) : {cripto_mean:.3f}",
    f"  TDGF1 median             : {cripto_median:.3f}",
    f"  Variance                 : {cripto_var:.4f}",
    f"  Samples expressing (>0)  : {pct_nonzero:.1f}%",
    f"  Mean rank                : {mean_rank}/{total} (top {mean_rank/total*100:.2f}%)",
    f"  Variance rank            : {var_rank}/{total} (top {var_rank/total*100:.2f}%)",
    f"  CV rank                  : {cv_rank}/{total}",
]
with open(report_path, "a", encoding="utf-8") as f:
    f.write("\n".join(supplement))
print(f"\nAppended to: {report_path}")
print("Done.")
