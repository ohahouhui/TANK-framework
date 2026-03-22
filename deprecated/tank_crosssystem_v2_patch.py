"""
TANK Cross-System Explorer v2 — PATCH (fix empty results + reuse annotations)
Reuses TANK_gene_annotations.csv so no API calls needed on re-run.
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

# ── Config ────────────────────────────────────────────────────────────────────
MATRIX_PATH    = r"C:\Users\surface\Desktop\TANK_rerun\TANK_pan33_top1pct_matrix.csv"
ANN_PATH       = r"C:\Users\surface\Desktop\TANK_rerun\TANK_gene_annotations.csv"
OUT_DIR        = Path(r"C:\Users\surface\Desktop\TANK_rerun")
MIN_CANCERS    = 3

REPORT = []
def log(msg):
    print(msg)
    REPORT.append(str(msg))

CANCER_METADATA = {
    "ACC":  ("mesoderm",      "endocrine"),
    "BLCA": ("endoderm",      "urinary"),
    "BRCA": ("ectoderm",      "reproductive"),
    "CESC": ("endoderm",      "reproductive"),
    "CHOL": ("endoderm",      "GI_hepatic"),
    "COAD": ("endoderm",      "GI_lower"),
    "DLBC": ("mesoderm",      "hematopoietic"),
    "ESCA": ("endoderm",      "GI_upper"),
    "GBM":  ("neuroectoderm", "CNS"),
    "HNSC": ("ectoderm",      "HNSC"),
    "KICH": ("mesoderm",      "urinary"),
    "KIRC": ("mesoderm",      "urinary"),
    "KIRP": ("mesoderm",      "urinary"),
    "LAML": ("mesoderm",      "hematopoietic"),
    "LGG":  ("neuroectoderm", "CNS"),
    "LIHC": ("endoderm",      "GI_hepatic"),
    "LUAD": ("endoderm",      "lung"),
    "LUSC": ("endoderm",      "lung"),
    "MESO": ("mesoderm",      "pleural"),
    "OV":   ("mesoderm",      "reproductive"),
    "PAAD": ("endoderm",      "GI_hepatic"),
    "PCPG": ("neuroectoderm", "endocrine"),
    "PRAD": ("endoderm",      "reproductive"),
    "READ": ("endoderm",      "GI_lower"),
    "SARC": ("mesoderm",      "soft_tissue"),
    "SKCM": ("neuroectoderm", "skin"),
    "STAD": ("endoderm",      "GI_upper"),
    "TGCT": ("mesoderm",      "reproductive"),
    "THCA": ("endoderm",      "endocrine"),
    "THYM": ("endoderm",      "immune"),
    "UCEC": ("mesoderm",      "reproductive"),
    "UCS":  ("mesoderm",      "reproductive"),
    "UVM":  ("neuroectoderm", "eye"),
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
    gl1,ts1 = CANCER_METADATA[c1]; gl2,ts2 = CANCER_METADATA[c2]
    return GERM_DIST.get((gl1,gl2),2) + tissue_dist(ts1,ts2)


# ── Load ──────────────────────────────────────────────────────────────────────
log("Loading matrix...")
df = pd.read_csv(MATRIX_PATH, index_col=0)
cancer_cols = [c for c in df.columns if c in CANCER_METADATA]
df = df[cancer_cols]

vals = df.values.flatten(); vals = vals[~np.isnan(vals)]
if vals.max() <= 1.0:
    binary = df.copy().fillna(0)
elif vals.max() <= 100:
    binary = (df <= 1.0).astype(float).fillna(0)
else:
    binary = (df <= len(df)*0.01).astype(float).fillna(0)

log(f"  Matrix: {df.shape}, cancer cols: {len(cancer_cols)}")
log(f"  Genes hitting ≥{MIN_CANCERS} cancers (raw): {(binary.sum(axis=1)>=MIN_CANCERS).sum()}")

# ── Load saved annotations ────────────────────────────────────────────────────
log(f"\nLoading annotations: {ANN_PATH}")
ann = pd.read_csv(ANN_PATH)
log(f"  {len(ann)} genes annotated")
log(f"  Gene types: {dict(ann.gene_type.value_counts().head(8))}")

# Build lookup
ann_map = {}
for _, row in ann.iterrows():
    ann_map[row.gene_id] = {
        "symbol":    str(row.get("symbol","")) if pd.notna(row.get("symbol","")) else "",
        "gene_type": str(row.get("gene_type","unknown")),
        "chrom":     str(row.get("chrom","")) if pd.notna(row.get("chrom","")) else "",
        "name":      str(row.get("name",""))  if pd.notna(row.get("name",""))  else "",
    }

# ── Filter ────────────────────────────────────────────────────────────────────
log("\nFiltering...")
keep_ids = set()
removed = {"Y_chr":0,"pseudo":0,"ncrna":0,"kept":0}

for gid in binary.index:
    info = ann_map.get(gid, {"gene_type":"unknown","chrom":"","name":"","symbol":""})
    gt   = info["gene_type"].lower()
    ch   = info["chrom"].upper()
    nm   = info["name"].lower()
    sym  = info["symbol"].lower()

    # Y chromosome
    if ch == "Y":
        removed["Y_chr"] += 1; continue
    # Pseudogene
    if "pseudo" in gt or "pseudogene" in nm:
        removed["pseudo"] += 1; continue
    # Non-coding RNA
    ncrna_types = {"lncrna","ncrna","snrna","snorna","mirna","rrna","trna","misc_rna","antisense"}
    if gt in ncrna_types or "non-coding" in nm or "noncoding" in nm or \
       nm.startswith("linc") or sym.startswith("linc") or \
       ("lncrna" in gt) or gt == "ncrna":
        removed["ncrna"] += 1; continue

    keep_ids.add(gid)
    removed["kept"] += 1

log(f"  Y-chromosome removed : {removed['Y_chr']}")
log(f"  Pseudogenes removed  : {removed['pseudo']}")
log(f"  ncRNA/lncRNA removed : {removed['ncrna']}")
log(f"  Genes kept           : {removed['kept']}")

binary_f = binary[binary.index.isin(keep_ids)]
log(f"  Genes hitting ≥{MIN_CANCERS} cancers (filtered): {(binary_f.sum(axis=1)>=MIN_CANCERS).sum()}")

# ── Score ─────────────────────────────────────────────────────────────────────
log("\nScoring...")
results = []
for gene in binary_f.index:
    hits = [c for c in binary_f.columns if binary_f.loc[gene, c] == 1]
    n = len(hits)
    if n < MIN_CANCERS:
        continue

    pairs = list(combinations(hits, 2))
    dists = [pair_dist(c1,c2) for c1,c2 in pairs]
    mean_d = float(np.mean(dists))
    max_d  = float(np.max(dists))
    score  = round(n * mean_d, 3)

    gls = set()
    for c in hits:
        if c in CANCER_METADATA:
            gls.add(CANCER_METADATA[c][0])

    info = ann_map.get(gene, {})
    sym  = info.get("symbol","") or gene
    results.append({
        "gene_id":      gene,
        "symbol":       sym,
        "gene_type":    info.get("gene_type","unknown"),
        "chrom":        info.get("chrom",""),
        "n_cancers":    n,
        "mean_dist":    mean_d,
        "max_dist":     max_d,
        "cross_score":  score,
        "n_germ_layers":len(gls),
        "germ_layers":  "/".join(sorted(gls)),
        "hit_cancers":  ",".join(hits),
    })

if not results:
    log("\n[ERROR] No genes passed all filters with ≥3 cancers.")
    log("Check that the matrix values and threshold are compatible.")
    log(f"Sample binary values:\n{binary_f.head(3)}")
else:
    df_scores = pd.DataFrame(results).sort_values("cross_score", ascending=False).reset_index(drop=True)
    log(f"  Scored {len(df_scores)} genes")

    # Save
    out_csv = OUT_DIR / "TANK_crosssystem_v2_hits.csv"
    df_scores.to_csv(out_csv, index=False)
    log(f"  Saved: {out_csv}")

    # ── Report ────────────────────────────────────────────────────────────────
    known = {"PRAME","TP53","KRAS","MUC16","MSLN","HER2","EGFR","CDH1","VIM","MKI67",
             "ACTB","GAPDH","PCNA","TOP2A","MYC","VEGFA","CCND1","CDK4","RB1","PIK3CA"}

    log("\n" + "="*70)
    log("TOP 30 — ALL PROTEIN-CODING (≥2 germ layers)")
    log("="*70)
    top = df_scores[df_scores.n_germ_layers >= 2].head(30)
    for i, (_, r) in enumerate(top.iterrows(), 1):
        log(f"{i:>3}. {r.symbol:<16} {r.n_cancers:>2}c  {int(r.n_germ_layers)}gl  "
            f"score={r.cross_score:>6.1f}  chr{r.chrom}")
        log(f"     {r.hit_cancers}")

    log("\n" + "="*70)
    log("TOP 15 NOVEL (excluding common cancer genes)")
    log("="*70)
    novel = df_scores[
        (df_scores.n_germ_layers >= 3) &
        (~df_scores.symbol.isin(known))
    ].head(15)

    for i, (_, r) in enumerate(novel.iterrows(), 1):
        log(f"\n{'★' if i<=3 else ' '} #{i}  {r.symbol}  "
            f"({r.n_cancers} cancers, {int(r.n_germ_layers)} germ layers, score {r.cross_score:.1f})")
        log(f"     Gene type : {r.gene_type}  |  Chr: {r.chrom}")
        log(f"     Cancers   : {r.hit_cancers}")
        log(f"     Germ layers: {r.germ_layers}")

    # ── Figure ────────────────────────────────────────────────────────────────
    log("\nGenerating figure...")
    top20 = df_scores[df_scores.n_germ_layers >= 2].head(20)

    fig, axes = plt.subplots(1, 2, figsize=(17, 7))

    ax = axes[0]
    sc = ax.scatter(top20.n_cancers, top20.mean_dist,
                    s=top20.cross_score * 5,
                    c=top20.n_germ_layers, cmap="RdYlGn", vmin=1, vmax=4,
                    alpha=0.85, edgecolors="black", lw=0.6, zorder=3)
    plt.colorbar(sc, ax=ax, label="Germ layers hit")
    for _, r in top20.head(12).iterrows():
        ax.annotate(r.symbol, (r.n_cancers, r.mean_dist),
                    textcoords="offset points", xytext=(5,3), fontsize=8, fontweight="bold")
    ax.axhline(2.0, color="#E74C3C", ls="--", lw=1, alpha=0.5, label="cross-germ-layer threshold")
    ax.set_xlabel("Cancer types in top 1% variance")
    ax.set_ylabel("Mean pairwise embryonic distance (0–4)")
    ax.set_title("A.  Cross-System Score\nProtein-coding only · Y/pseudo/ncRNA filtered",
                 fontweight="bold")
    ax.legend(fontsize=8)

    ax = axes[1]
    y = range(len(top20))
    cmap_b = plt.cm.RdYlGn
    colors = [cmap_b((gl-1)/3) for gl in top20.n_germ_layers]
    ax.barh(y, top20.cross_score, color=colors, alpha=0.85, edgecolor="white", lw=0.4)
    ax.set_yticks(y)
    ax.set_yticklabels([r.symbol for _,r in top20.iterrows()], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Cross-system score")
    ax.set_title("B.  Top 20 Cross-System Genes\n(green=4 germ layers, yellow=3, red=2)",
                 fontweight="bold")
    for i, (_, r) in enumerate(top20.iterrows()):
        ax.text(r.cross_score+0.3, i,
                f"  {r.n_cancers}c/{int(r.n_germ_layers)}gl  chr{r.chrom}",
                va="center", fontsize=7.5, color="#444")

    plt.suptitle("TANK Cross-System Explorer v2: Genuine Protein-Coding Pan-Cancer Genes\n"
                 "Y / pseudogene / ncRNA removed",
                 fontweight="bold", fontsize=12)
    plt.tight_layout(rect=[0,0,1,0.93])
    out_fig = OUT_DIR / "TANK_crosssystem_v2_figure.png"
    plt.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close()
    log(f"  → {out_fig}")

# Save report
(OUT_DIR / "TANK_crosssystem_v2_report.txt").write_text("\n".join(REPORT), encoding="utf-8")
log("\nDone.")
