"""
TANK Cross-System Explorer v2 — FINAL FIX
Handles percentile values in 0-1 decimal format (e.g. 0.19 = top 19%)
Top 1% threshold = value <= 0.01
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from itertools import combinations
from pathlib import Path

warnings.filterwarnings("ignore")

MATRIX_PATH = r"C:\Users\surface\Desktop\TANK_rerun\TANK_pan33_top1pct_matrix.csv"
ANN_PATH    = r"C:\Users\surface\Desktop\TANK_rerun\TANK_gene_annotations.csv"
OUT_DIR     = Path(r"C:\Users\surface\Desktop\TANK_rerun")
MIN_CANCERS = 3

REPORT = []
def log(msg):
    print(msg)
    REPORT.append(str(msg))

CANCER_METADATA = {
    "ACC":  ("mesoderm","endocrine"),    "BLCA": ("endoderm","urinary"),
    "BRCA": ("ectoderm","reproductive"), "CESC": ("endoderm","reproductive"),
    "CHOL": ("endoderm","GI_hepatic"),   "COAD": ("endoderm","GI_lower"),
    "DLBC": ("mesoderm","hematopoietic"),"ESCA": ("endoderm","GI_upper"),
    "GBM":  ("neuroectoderm","CNS"),     "HNSC": ("ectoderm","HNSC"),
    "KICH": ("mesoderm","urinary"),      "KIRC": ("mesoderm","urinary"),
    "KIRP": ("mesoderm","urinary"),      "LAML": ("mesoderm","hematopoietic"),
    "LGG":  ("neuroectoderm","CNS"),     "LIHC": ("endoderm","GI_hepatic"),
    "LUAD": ("endoderm","lung"),         "LUSC": ("endoderm","lung"),
    "MESO": ("mesoderm","pleural"),      "OV":   ("mesoderm","reproductive"),
    "PAAD": ("endoderm","GI_hepatic"),   "PCPG": ("neuroectoderm","endocrine"),
    "PRAD": ("endoderm","reproductive"), "READ": ("endoderm","GI_lower"),
    "SARC": ("mesoderm","soft_tissue"),  "SKCM": ("neuroectoderm","skin"),
    "STAD": ("endoderm","GI_upper"),     "TGCT": ("mesoderm","reproductive"),
    "THCA": ("endoderm","endocrine"),    "THYM": ("endoderm","immune"),
    "UCEC": ("mesoderm","reproductive"), "UCS":  ("mesoderm","reproductive"),
    "UVM":  ("neuroectoderm","eye"),
}

GERM_DIST = {
    ("endoderm","endoderm"):0,("mesoderm","mesoderm"):0,
    ("ectoderm","ectoderm"):0,("neuroectoderm","neuroectoderm"):0,
    ("ectoderm","neuroectoderm"):0,("neuroectoderm","ectoderm"):0,
    ("endoderm","mesoderm"):1,("mesoderm","endoderm"):1,
    ("mesoderm","ectoderm"):1,("ectoderm","mesoderm"):1,
    ("mesoderm","neuroectoderm"):1,("neuroectoderm","mesoderm"):1,
    ("endoderm","ectoderm"):2,("ectoderm","endoderm"):2,
    ("endoderm","neuroectoderm"):2,("neuroectoderm","endoderm"):2,
}

def tissue_dist(s1, s2):
    if s1 == s2: return 0
    related = {
        frozenset(["GI_upper","GI_lower"]),frozenset(["GI_upper","GI_hepatic"]),
        frozenset(["GI_lower","GI_hepatic"]),frozenset(["CNS","neuroectoderm"]),
        frozenset(["reproductive","endocrine"]),frozenset(["urinary","reproductive"]),
        frozenset(["hematopoietic","immune"]),frozenset(["lung","pleural"]),
    }
    return 1 if frozenset([s1,s2]) in related else 2

def pair_dist(c1, c2):
    if c1 not in CANCER_METADATA or c2 not in CANCER_METADATA: return 2
    gl1,ts1=CANCER_METADATA[c1]; gl2,ts2=CANCER_METADATA[c2]
    return GERM_DIST.get((gl1,gl2),2) + tissue_dist(ts1,ts2)

# ── Load matrix ───────────────────────────────────────────────────────────────
log("Loading matrix...")
df = pd.read_csv(MATRIX_PATH, index_col=0)
cancer_cols = [c for c in df.columns if c in CANCER_METADATA]
df = df[cancer_cols]
log(f"  Shape: {df.shape}")

# Detect format from sample values
sample_vals = df.values.flatten()
sample_vals = sample_vals[~np.isnan(sample_vals)]
vmax = sample_vals.max()
vmin_nonzero = sample_vals[sample_vals > 0].min() if (sample_vals > 0).any() else 0

log(f"  Value range: {sample_vals.min():.4f} – {vmax:.4f}")
log(f"  Min non-zero: {vmin_nonzero:.4f}")

# Determine threshold for "top 1%"
if vmax <= 1.0:
    # Decimal format: 0.01 = top 1%, 0.19 = top 19%
    # Top 1% = value <= 0.01
    threshold = 0.01
    log(f"  Format: DECIMAL percentile (0–1).  Threshold: <= {threshold}")
elif vmax <= 100:
    # Integer percentile: 1 = top 1%
    threshold = 1.0
    log(f"  Format: INTEGER percentile (0–100).  Threshold: <= {threshold}")
else:
    # Raw rank numbers
    threshold = len(df) * 0.01
    log(f"  Format: RAW RANK.  Threshold: <= {threshold:.0f}")

binary = (df <= threshold).astype(float)
binary = binary.fillna(0)

n_hits = (binary.sum(axis=1) >= MIN_CANCERS).sum()
log(f"  Genes hitting ≥{MIN_CANCERS} cancers: {n_hits}")

# Show which genes hit most cancers (sanity check)
top_hits = binary.sum(axis=1).sort_values(ascending=False).head(5)
log(f"  Top 5 by n_cancers_hit:")
for gid, cnt in top_hits.items():
    log(f"    {gid}: {int(cnt)} cancers")

# ── Load annotations ──────────────────────────────────────────────────────────
log(f"\nLoading annotations: {ANN_PATH}")
ann = pd.read_csv(ANN_PATH)
log(f"  {len(ann)} genes annotated")

# Build lookup keyed on gene_id
ann_map = {}
for _, row in ann.iterrows():
    gid = str(row.get("gene_id",""))
    ann_map[gid] = {
        "symbol":    str(row.get("symbol","")) if pd.notna(row.get("symbol","")) else "",
        "gene_type": str(row.get("gene_type","unknown")),
        "chrom":     str(row.get("chrom",""))  if pd.notna(row.get("chrom",""))  else "",
        "name":      str(row.get("name",""))   if pd.notna(row.get("name",""))   else "",
    }

log(f"  ann_map keys sample: {list(ann_map.keys())[:3]}")
log(f"  matrix index sample: {list(binary.index[:3])}")

# ── Filter — work directly on binary index ────────────────────────────────────
log("\nFiltering...")
counts = {"Y_chr":0,"pseudo":0,"ncrna":0,"kept":0,"no_ann":0}
keep_mask = []

for gid in binary.index:
    info = ann_map.get(str(gid), None)

    if info is None:
        # No annotation → keep but flag
        counts["no_ann"] += 1
        keep_mask.append(True)
        continue

    gt  = info["gene_type"].lower().strip()
    ch  = info["chrom"].upper().strip()
    nm  = info["name"].lower().strip()
    sym = info["symbol"].lower().strip()

    # Y chromosome
    if ch == "Y":
        counts["Y_chr"] += 1
        keep_mask.append(False)
        continue

    # Pseudogene
    if "pseudo" in gt or "pseudogene" in nm:
        counts["pseudo"] += 1
        keep_mask.append(False)
        continue

    # Non-coding RNA
    ncrna_types = {"lncrna","ncrna","snrna","snorna","mirna","rrna",
                   "trna","misc_rna","antisense","lnc_rna"}
    if (gt in ncrna_types or gt == "ncrna" or
        "non-coding" in nm or "noncoding" in nm or
        nm.startswith("linc") or sym.startswith("linc") or
        "long intergenic" in nm):
        counts["ncrna"] += 1
        keep_mask.append(False)
        continue

    counts["kept"] += 1
    keep_mask.append(True)

keep_mask = pd.Series(keep_mask, index=binary.index)
binary_f  = binary[keep_mask]

log(f"  Y-chr removed  : {counts['Y_chr']}")
log(f"  Pseudo removed : {counts['pseudo']}")
log(f"  ncRNA removed  : {counts['ncrna']}")
log(f"  No annotation  : {counts['no_ann']} (kept)")
log(f"  Genes kept     : {len(binary_f)}")
log(f"  Hitting ≥{MIN_CANCERS} cancers after filter: {(binary_f.sum(axis=1)>=MIN_CANCERS).sum()}")

# ── Score ─────────────────────────────────────────────────────────────────────
log("\nScoring...")
results = []

for gid in binary_f.index:
    row_vals = binary_f.loc[gid]
    hits = [c for c in binary_f.columns if row_vals[c] == 1.0]
    n = len(hits)
    if n < MIN_CANCERS:
        continue

    pairs = list(combinations(hits, 2))
    dists = [pair_dist(c1,c2) for c1,c2 in pairs]
    mean_d = float(np.mean(dists))
    score  = round(n * mean_d, 3)

    gls = set()
    for c in hits:
        if c in CANCER_METADATA:
            gls.add(CANCER_METADATA[c][0])

    info = ann_map.get(str(gid), {})
    sym  = info.get("symbol","") or str(gid)

    results.append({
        "gene_id":       gid,
        "symbol":        sym,
        "gene_type":     info.get("gene_type","unknown"),
        "chrom":         info.get("chrom",""),
        "n_cancers":     n,
        "mean_dist":     mean_d,
        "cross_score":   score,
        "n_germ_layers": len(gls),
        "germ_layers":   "/".join(sorted(gls)),
        "hit_cancers":   ",".join(sorted(hits)),
    })

log(f"  Genes scored: {len(results)}")

if not results:
    log("\n[ERROR] Still no results. Printing diagnostics:")
    log(f"  binary_f shape: {binary_f.shape}")
    log(f"  Sum per gene (sample):\n{binary_f.sum(axis=1).sort_values(ascending=False).head(10)}")
    log(f"  Value sample:\n{binary_f.iloc[:3,:5]}")
else:
    df_scores = pd.DataFrame(results).sort_values("cross_score", ascending=False).reset_index(drop=True)

    # Save
    out_csv = OUT_DIR / "TANK_crosssystem_v2_hits.csv"
    df_scores.to_csv(out_csv, index=False)
    log(f"  Saved: {out_csv}")

    # ── Report ────────────────────────────────────────────────────────────────
    known = {"PRAME","TP53","KRAS","MUC16","MSLN","HER2","EGFR","CDH1",
             "VIM","MKI67","ACTB","GAPDH","PCNA","TOP2A","MYC","VEGFA",
             "CCND1","CDK4","RB1","PIK3CA","BRCA1","BRCA2","APC"}

    log("\n" + "="*70)
    log("TOP 30 PROTEIN-CODING CROSS-SYSTEM GENES (≥2 germ layers)")
    log("="*70)
    top = df_scores[df_scores.n_germ_layers >= 2].head(30)
    for i, (_, r) in enumerate(top.iterrows(), 1):
        log(f"{i:>3}. {r.symbol:<16} {r.n_cancers:>2}c  {int(r.n_germ_layers)}gl  "
            f"score={r.cross_score:>6.1f}  chr{r.chrom}")
        log(f"     → {r.hit_cancers}")

    log("\n" + "="*70)
    log("★ TOP 10 NOVEL (≥3 germ layers, not common cancer genes)")
    log("="*70)
    novel = df_scores[
        (df_scores.n_germ_layers >= 3) &
        (~df_scores.symbol.isin(known))
    ].head(10)

    for i, (_, r) in enumerate(novel.iterrows(), 1):
        star = "★★★" if i == 1 else ("★★" if i == 2 else "★")
        log(f"\n{star} #{i}  {r.symbol}")
        log(f"     Cancers ({r.n_cancers}): {r.hit_cancers}")
        log(f"     Germ layers ({int(r.n_germ_layers)}): {r.germ_layers}")
        log(f"     Cross-score: {r.cross_score:.1f}  |  Chr: {r.chrom}  |  Type: {r.gene_type}")

    # ── Figure ────────────────────────────────────────────────────────────────
    top20 = df_scores[df_scores.n_germ_layers >= 2].head(20)

    fig, axes = plt.subplots(1, 2, figsize=(17, 7))

    ax = axes[0]
    sc = ax.scatter(top20.n_cancers, top20.mean_dist,
                    s=top20.cross_score * 5,
                    c=top20.n_germ_layers, cmap="RdYlGn", vmin=1, vmax=4,
                    alpha=0.85, edgecolors="black", lw=0.6, zorder=3)
    plt.colorbar(sc, ax=ax, label="Germ layers hit")
    for _, r in top20.head(14).iterrows():
        ax.annotate(r.symbol, (r.n_cancers, r.mean_dist),
                    textcoords="offset points", xytext=(5,3),
                    fontsize=8, fontweight="bold")
    ax.axhline(2.0, color="#E74C3C", ls="--", lw=1, alpha=0.5)
    ax.set_xlabel("Cancer types in top 1% variance")
    ax.set_ylabel("Mean pairwise embryonic distance")
    ax.set_title("A.  Cross-System Score\nProtein-coding · Y/pseudo/ncRNA filtered",
                 fontweight="bold")

    ax = axes[1]
    y = range(len(top20))
    cmap_b = plt.cm.RdYlGn
    colors = [cmap_b((gl-1)/3) for gl in top20.n_germ_layers]
    ax.barh(y, top20.cross_score, color=colors, alpha=0.85,
            edgecolor="white", lw=0.4)
    ax.set_yticks(y)
    ax.set_yticklabels(top20.symbol.tolist(), fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Cross-system score")
    ax.set_title("B.  Top 20 Protein-Coding Cross-System Genes",
                 fontweight="bold")
    for i,(_, r) in enumerate(top20.iterrows()):
        ax.text(r.cross_score+0.3, i,
                f"  {r.n_cancers}c/{int(r.n_germ_layers)}gl chr{r.chrom}",
                va="center", fontsize=7.5, color="#444")

    plt.suptitle("TANK Cross-System Explorer v2: Pan-Cancer Variance Genes\n"
                 "Y-chromosome / pseudogene / ncRNA removed",
                 fontweight="bold", fontsize=12)
    plt.tight_layout(rect=[0,0,1,0.93])
    out_fig = OUT_DIR / "TANK_crosssystem_v2_figure.png"
    plt.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close()
    log(f"\n  → Figure: {out_fig}")

(OUT_DIR/"TANK_crosssystem_v2_report.txt").write_text("\n".join(REPORT), encoding="utf-8")
log("\nDone. 第一名是谁？")
