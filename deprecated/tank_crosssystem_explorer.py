"""
TANK Project — Cross-System Co-occurrence Explorer
===================================================
Core question: Which genes hit top-1% variance in cancer types with
the MOST DISTANT embryonic origins?

The logic:
  - Gastric + Esophageal + Colorectal = boring (all gut endoderm)
  - Breast + Ovarian + Uterine = boring (all hormone-related)
  - Ovarian + Neuroblastoma + Head&Neck = INTERESTING (all three germ layers)

Genes that recur across embryologically distant cancers cannot be
explained by shared tissue biology. They point to:
  (A) A fundamental cancer mechanism (proliferation, immune evasion)
  (B) A universal therapeutic vulnerability

This is different from PRAME (cancer-testis, known) or HER2 (growth
factor, known). We're looking for the UNKNOWN universals.

Usage:
    python tank_crosssystem_explorer.py

Inputs:
    TANK_pan33_top1pct_matrix.csv   (gene x cancer_type percentile matrix)
    TANK_candidates_annotated.csv   (optional: for DepMap scores)

Outputs:
    TANK_crosssystem_heatmap.png        ← cancer co-occurrence heatmap
    TANK_crosssystem_candidates.png     ← top cross-system genes
    TANK_crosssystem_network.png        ← gene x cancer bipartite view
    TANK_crosssystem_hits.csv           ← ranked candidate table
    TANK_crosssystem_report.txt         ← findings summary

Author: Xiaoqi (Simon) Hu · 2026-03
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from itertools import combinations
from pathlib import Path
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, dendrogram

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
MATRIX_PATH    = r"C:\Users\surface\Desktop\TANK_rerun\TANK_pan33_top1pct_matrix.csv"
ANNOTATED_PATH = r"C:\Users\surface\Desktop\TANK_rerun\TANK_candidates_annotated.csv"
OUT_DIR        = Path(r"C:\Users\surface\Desktop\TANK_rerun")

# Top-1% threshold in percentile matrix (values are percentiles, lower = better rank)
# If matrix stores rank percentile: top1% = value <= 1.0
# If matrix stores 0/1 flags: already binary
# We'll auto-detect below.
TOP1_THRESHOLD = 1.0   # percentile value meaning "in top 1%"

plt.rcParams.update({
    "figure.dpi": 150,
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

REPORT = []
def log(msg):
    print(msg)
    REPORT.append(str(msg))


# ══════════════════════════════════════════════════════════════════════════════
# Embryonic origin classification
# Germ layer distance matrix — the scientific heart of this analysis
# ══════════════════════════════════════════════════════════════════════════════

# Each cancer type assigned to primary embryonic origin + tissue system
# Distance 0 = same tissue, 1 = same germ layer, 2 = different germ layer,
# 3 = maximally distant (e.g., neuroectoderm vs. endoderm epithelium)

CANCER_METADATA = {
    # TCGA code : (full name, germ_layer, tissue_system, color)
    "ACC":  ("Adrenocortical",        "mesoderm",      "endocrine",       "#E74C3C"),
    "BLCA": ("Bladder",               "endoderm",      "urinary",         "#3498DB"),
    "BRCA": ("Breast",                "ectoderm",      "reproductive",    "#E91E8C"),
    "CESC": ("Cervical",              "endoderm",      "reproductive",    "#C0392B"),
    "CHOL": ("Cholangiocarcinoma",    "endoderm",      "GI_hepatic",      "#F39C12"),
    "COAD": ("Colorectal",            "endoderm",      "GI_lower",        "#27AE60"),
    "DLBC": ("Lymphoma",              "mesoderm",      "hematopoietic",   "#8E44AD"),
    "ESCA": ("Esophageal",            "endoderm",      "GI_upper",        "#16A085"),
    "GBM":  ("Glioblastoma",          "neuroectoderm", "CNS",             "#2C3E50"),
    "HNSC": ("Head & Neck",           "ectoderm",      "HNSC",            "#D35400"),
    "KICH": ("Kidney ChromoPhobe",    "mesoderm",      "urinary",         "#1ABC9C"),
    "KIRC": ("Kidney Clear Cell",     "mesoderm",      "urinary",         "#2ECC71"),
    "KIRP": ("Kidney Papillary",      "mesoderm",      "urinary",         "#27AE60"),
    "LAML": ("Acute Myeloid Leuk.",   "mesoderm",      "hematopoietic",   "#9B59B6"),
    "LGG":  ("Low Grade Glioma",      "neuroectoderm", "CNS",             "#34495E"),
    "LIHC": ("Liver",                 "endoderm",      "GI_hepatic",      "#E67E22"),
    "LUAD": ("Lung Adenocarcinoma",   "endoderm",      "lung",            "#5DADE2"),
    "LUSC": ("Lung Squamous",         "endoderm",      "lung",            "#2980B9"),
    "MESO": ("Mesothelioma",          "mesoderm",      "pleural",         "#85C1E9"),
    "OV":   ("Ovarian",               "mesoderm",      "reproductive",    "#F1948A"),
    "PAAD": ("Pancreatic",            "endoderm",      "GI_hepatic",      "#F0B27A"),
    "PCPG": ("Pheochromocytoma",      "neuroectoderm", "endocrine",       "#A569BD"),
    "PRAD": ("Prostate",              "endoderm",      "reproductive",    "#5499C7"),
    "READ": ("Rectal",                "endoderm",      "GI_lower",        "#58D68D"),
    "SARC": ("Sarcoma",               "mesoderm",      "soft_tissue",     "#EC7063"),
    "SKCM": ("Melanoma",              "neuroectoderm", "skin",            "#1C2833"),
    "STAD": ("Gastric",               "endoderm",      "GI_upper",        "#117A65"),
    "TGCT": ("Testicular",            "mesoderm",      "reproductive",    "#2471A3"),
    "THCA": ("Thyroid",               "endoderm",      "endocrine",       "#A93226"),
    "THYM": ("Thymoma",               "endoderm",      "immune",          "#6C3483"),
    "UCEC": ("Uterine Corpus",        "mesoderm",      "reproductive",    "#D98880"),
    "UCS":  ("Uterine Carcinosarcoma","mesoderm",      "reproductive",    "#CD6155"),
    "UVM":  ("Uveal Melanoma",        "neuroectoderm", "eye",             "#17202A"),
}

# Germ layer distance: same=0, adjacent=1, distant=2
GERM_LAYER_DIST = {
    ("endoderm",      "endoderm"):      0,
    ("mesoderm",      "mesoderm"):      0,
    ("ectoderm",      "ectoderm"):      0,
    ("neuroectoderm", "neuroectoderm"): 0,
    ("endoderm",      "mesoderm"):      1,
    ("mesoderm",      "endoderm"):      1,
    ("endoderm",      "ectoderm"):      2,
    ("ectoderm",      "endoderm"):      2,
    ("endoderm",      "neuroectoderm"): 2,
    ("neuroectoderm", "endoderm"):      2,
    ("mesoderm",      "ectoderm"):      1,
    ("ectoderm",      "mesoderm"):      1,
    ("mesoderm",      "neuroectoderm"): 1,
    ("neuroectoderm", "mesoderm"):      1,
    ("ectoderm",      "neuroectoderm"): 0,  # both surface ectoderm family
    ("neuroectoderm", "ectoderm"):      0,
}

# Tissue system distance: same=0, related=1, unrelated=2
def tissue_distance(sys1, sys2):
    if sys1 == sys2:
        return 0
    related = {
        frozenset(["GI_upper", "GI_lower"]),
        frozenset(["GI_upper", "GI_hepatic"]),
        frozenset(["GI_lower", "GI_hepatic"]),
        frozenset(["CNS", "neuroectoderm"]),
        frozenset(["reproductive", "endocrine"]),
        frozenset(["urinary", "reproductive"]),
        frozenset(["hematopoietic", "immune"]),
        frozenset(["lung", "pleural"]),
    }
    if frozenset([sys1, sys2]) in related:
        return 1
    return 2

def cancer_pair_distance(c1, c2):
    """Combined embryonic distance between two cancer types. Range 0-4."""
    if c1 not in CANCER_METADATA or c2 not in CANCER_METADATA:
        return 2  # default mid-distance for unknown
    _, gl1, ts1, _ = CANCER_METADATA[c1]
    _, gl2, ts2, _ = CANCER_METADATA[c2]
    gd = GERM_LAYER_DIST.get((gl1, gl2), 2)
    td = tissue_distance(ts1, ts2)
    return gd + td   # max = 4


# ══════════════════════════════════════════════════════════════════════════════
# Load matrix
# ══════════════════════════════════════════════════════════════════════════════
def load_matrix():
    log(f"Loading matrix: {MATRIX_PATH}")
    df = pd.read_csv(MATRIX_PATH, index_col=0)
    log(f"  Shape: {df.shape}  (genes × cancer types)")
    log(f"  Cancer types: {list(df.columns)}")
    log(f"  Value range: {df.values.min():.3f} – {df.values.max():.3f}")

    # Auto-detect format
    vals = df.values.flatten()
    vals = vals[~np.isnan(vals)]
    if vals.max() <= 1.0 and vals.min() >= 0:
        # Looks like 0/1 binary flags
        log("  Format detected: BINARY (0/1 flags)")
        binary = df
        thresh_used = 0.5
    elif vals.max() > 1.0:
        # Percentile matrix: top 1% = value <= 1.0 (or <= 0.01 if 0-1 scale)
        if vals.max() <= 100:
            log("  Format detected: PERCENTILE (0-100 scale, top1% = value <= 1.0)")
            binary = (df <= TOP1_THRESHOLD).astype(int)
            thresh_used = TOP1_THRESHOLD
        else:
            log("  Format detected: RANK (absolute rank numbers)")
            # Convert to binary: top 1% of total genes (~607)
            total_genes = len(df)
            thresh = total_genes * 0.01
            binary = (df <= thresh).astype(int)
            thresh_used = thresh
    else:
        log("  Format unclear — treating as binary ≥ 0.5")
        binary = (df >= 0.5).astype(int)
        thresh_used = 0.5

    log(f"  Threshold used: {thresh_used}")
    log(f"  Genes in top 1% of at least 1 cancer: {(binary.sum(axis=1) >= 1).sum()}")
    log(f"  Genes in top 1% of ≥ 3 cancers: {(binary.sum(axis=1) >= 3).sum()}")
    log(f"  Genes in top 1% of ≥ 5 cancers: {(binary.sum(axis=1) >= 5).sum()}")
    log(f"  Genes in top 1% of ≥ 10 cancers: {(binary.sum(axis=1) >= 10).sum()}")
    return df, binary


# ══════════════════════════════════════════════════════════════════════════════
# Compute cross-system score for each gene
# ══════════════════════════════════════════════════════════════════════════════
def compute_crosssystem_scores(binary):
    log("\nComputing cross-system scores...")

    # For each gene, find which cancer types it hits
    # Then compute: mean pairwise embryonic distance across all hit cancer pairs
    # Score = n_cancers_hit × mean_pairwise_distance
    # (penalizes genes that hit many cancers but all related)

    cancer_cols = [c for c in binary.columns if c in CANCER_METADATA]
    log(f"  Cancer types with metadata: {len(cancer_cols)}/{len(binary.columns)}")
    missing = [c for c in binary.columns if c not in CANCER_METADATA]
    if missing:
        log(f"  Missing metadata for: {missing} — using default distance 2")

    results = []
    for gene in binary.index:
        hit_cancers = [c for c in binary.columns if binary.loc[gene, c] == 1]
        n_hits = len(hit_cancers)

        if n_hits < 2:
            results.append({
                "gene": gene, "n_cancers": n_hits,
                "mean_dist": 0, "max_dist": 0,
                "cross_score": 0, "hit_cancers": "",
                "germ_layers": "",
            })
            continue

        # Pairwise distances
        pairs = list(combinations(hit_cancers, 2))
        dists = [cancer_pair_distance(c1, c2) for c1, c2 in pairs]

        mean_d = np.mean(dists)
        max_d  = np.max(dists)

        # Cross-system score: reward high mean distance AND high n_cancers
        # Normalize: max possible dist = 4, max practical n_cancers = 33
        cross_score = n_hits * mean_d

        # Germ layers hit
        gls = set()
        for c in hit_cancers:
            if c in CANCER_METADATA:
                gls.add(CANCER_METADATA[c][1])
        n_germ_layers = len(gls)

        results.append({
            "gene": gene,
            "n_cancers": n_hits,
            "mean_dist": round(mean_d, 3),
            "max_dist": max_d,
            "cross_score": round(cross_score, 3),
            "n_germ_layers": n_germ_layers,
            "germ_layers": "/".join(sorted(gls)),
            "hit_cancers": ",".join(hit_cancers),
        })

    df_scores = pd.DataFrame(results).sort_values("cross_score", ascending=False)
    df_scores = df_scores.reset_index(drop=True)

    log(f"\n  Top 20 cross-system genes:")
    log(f"  {'Gene':<20} {'N_cancers':>10} {'Mean_dist':>10} {'Score':>10} {'Germ_layers'}")
    log(f"  {'-'*70}")
    for _, row in df_scores.head(20).iterrows():
        log(f"  {row.gene:<20} {row.n_cancers:>10} {row.mean_dist:>10.3f} "
            f"{row.cross_score:>10.3f}  {row.germ_layers}")

    return df_scores


# ══════════════════════════════════════════════════════════════════════════════
# Cancer co-occurrence heatmap (Figure 1)
# ══════════════════════════════════════════════════════════════════════════════
def plot_cancer_cooccurrence(binary):
    log("\nPlotting cancer co-occurrence heatmap...")

    # For each pair of cancer types, count how many genes hit both
    cancers = list(binary.columns)
    n = len(cancers)
    cooc = np.zeros((n, n))
    for i, c1 in enumerate(cancers):
        for j, c2 in enumerate(cancers):
            cooc[i, j] = (binary[c1] & binary[c2]).sum()

    cooc_df = pd.DataFrame(cooc, index=cancers, columns=cancers)

    # Color by germ layer for y-axis labels
    layer_colors = {
        "endoderm": "#27AE60",
        "mesoderm": "#E74C3C",
        "ectoderm": "#3498DB",
        "neuroectoderm": "#8E44AD",
    }
    row_colors = [layer_colors.get(
        CANCER_METADATA.get(c, ("", "endoderm", "", ""))[1], "#AAAAAA")
        for c in cancers]

    fig, ax = plt.subplots(figsize=(14, 12))
    cmap = LinearSegmentedColormap.from_list("cooc", ["#FFFFFF", "#1A5276"])
    im = ax.imshow(cooc_df.values, cmap=cmap, aspect="auto")
    plt.colorbar(im, ax=ax, label="Shared top-1% genes (co-occurrence count)")

    ax.set_xticks(range(n)); ax.set_xticklabels(cancers, rotation=90, fontsize=8)
    ax.set_yticks(range(n)); ax.set_yticklabels(cancers, fontsize=8)

    # Color y-axis tick labels by germ layer
    for ytick, color in zip(ax.get_yticklabels(), row_colors):
        ytick.set_color(color)

    ax.set_title("Cancer Type Co-occurrence in TANK Top-1% Variance Genes\n"
                 "Color intensity = number of shared high-variance genes  "
                 "|  Y-axis color = germ layer origin",
                 fontweight="bold", fontsize=11)

    # Legend for germ layers
    legend_patches = [mpatches.Patch(color=c, label=l)
                      for l, c in layer_colors.items()]
    ax.legend(handles=legend_patches, loc="upper right",
              fontsize=8, title="Germ layer", framealpha=0.9)

    plt.tight_layout()
    out = OUT_DIR / "TANK_crosssystem_heatmap.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    log(f"  → {out}")


# ══════════════════════════════════════════════════════════════════════════════
# Top cross-system candidates plot (Figure 2)
# ══════════════════════════════════════════════════════════════════════════════
def plot_top_candidates(df_scores, binary):
    log("\nPlotting top cross-system candidates...")

    # Take top 30 by cross_score, minimum 3 cancers
    top = df_scores[df_scores.n_cancers >= 3].head(30).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # Panel A: scatter — n_cancers vs mean_dist, sized by cross_score
    ax = axes[0]
    scatter = ax.scatter(
        top.n_cancers, top.mean_dist,
        s=top.cross_score * 8,
        c=top.n_germ_layers,
        cmap="RdYlGn", vmin=1, vmax=4,
        alpha=0.85, edgecolors="black", linewidths=0.5, zorder=3
    )
    plt.colorbar(scatter, ax=ax, label="Number of germ layers hit")

    # Annotate top 10
    for _, row in top.head(10).iterrows():
        ax.annotate(row.gene,
                    (row.n_cancers, row.mean_dist),
                    textcoords="offset points",
                    xytext=(5, 3), fontsize=7.5, fontweight="bold")

    ax.set_xlabel("Number of cancer types in top 1% variance", fontsize=10)
    ax.set_ylabel("Mean pairwise embryonic distance\n(0=same tissue → 4=maximally distant)",
                  fontsize=10)
    ax.set_title("A.  Cross-System Score\n(size = cross_score = n_cancers × mean_distance)",
                 fontweight="bold")
    ax.axhline(2.0, color="#E74C3C", ls="--", lw=1, alpha=0.6,
               label="Distance 2.0 = different germ layers")
    ax.legend(fontsize=8)

    # Panel B: horizontal bar — top 20 by cross_score
    ax = axes[1]
    top20 = top.head(20)
    y = range(len(top20))

    # Color bars by n_germ_layers
    cmap_bar = plt.cm.RdYlGn
    colors = [cmap_bar((gl - 1) / 3) for gl in top20.n_germ_layers]

    bars = ax.barh(y, top20.cross_score, color=colors, alpha=0.85,
                   edgecolor="white", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(top20.gene, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Cross-system score  (n_cancers × mean_embryonic_distance)")
    ax.set_title("B.  Top 20 Cross-System Candidates\n"
                 "(color = germ layers hit: green=4, yellow=3, red=1-2)",
                 fontweight="bold")

    # Annotate with n_cancers and germ layers
    for i, (_, row) in enumerate(top20.iterrows()):
        ax.text(row.cross_score + 0.3, i,
                f"  {row.n_cancers}c / {row.n_germ_layers}gl",
                va="center", fontsize=7.5, color="#333")

    plt.suptitle("TANK Cross-System Explorer: Genes with Unexpected Pan-Cancer Recurrence\n"
                 "Prioritizing genes that recur across embryologically DISTANT cancer types",
                 fontweight="bold", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "TANK_crosssystem_candidates.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    log(f"  → {out}")


# ══════════════════════════════════════════════════════════════════════════════
# Deep-dive: top 5 genes — which exact cancers do they hit?
# ══════════════════════════════════════════════════════════════════════════════
def plot_top5_deepdive(df_scores, binary):
    log("\nDeep-dive: top 5 cross-system genes...")

    top5 = df_scores[df_scores.n_cancers >= 3].head(5)
    genes = top5.gene.tolist()

    fig, axes = plt.subplots(1, len(genes), figsize=(4 * len(genes), 6))
    if len(genes) == 1:
        axes = [axes]

    layer_colors = {
        "endoderm": "#27AE60", "mesoderm": "#E74C3C",
        "ectoderm": "#3498DB", "neuroectoderm": "#8E44AD",
    }

    for ax, gene in zip(axes, genes):
        row = top5[top5.gene == gene].iloc[0]
        hit_cancers = [c for c in row.hit_cancers.split(",") if c]

        # All 33 cancers — which are hits?
        all_cancers = list(binary.columns)
        is_hit = [1 if c in hit_cancers else 0 for c in all_cancers]

        # Colors by germ layer
        bar_colors = []
        for c, h in zip(all_cancers, is_hit):
            if h:
                gl = CANCER_METADATA.get(c, ("", "endoderm", "", ""))[1]
                bar_colors.append(layer_colors.get(gl, "#AAAAAA"))
            else:
                bar_colors.append("#EEEEEE")

        ax.barh(range(len(all_cancers)), is_hit, color=bar_colors,
                edgecolor="white", linewidth=0.3)
        ax.set_yticks(range(len(all_cancers)))
        ax.set_yticklabels(all_cancers, fontsize=7)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["miss", "hit"], fontsize=8)
        ax.set_title(f"{gene}\n{row.n_cancers} cancers\nscore={row.cross_score:.1f}",
                     fontweight="bold", fontsize=9)
        ax.invert_yaxis()

        # Color y-axis labels by germ layer
        for ytick, cancer in zip(ax.get_yticklabels(), all_cancers):
            gl   = CANCER_METADATA.get(cancer, ("", "endoderm", "", ""))[1]
            col  = layer_colors.get(gl, "#AAAAAA")
            weight = "bold" if cancer in hit_cancers else "normal"
            ytick.set_color(col if cancer in hit_cancers else "#CCCCCC")
            ytick.set_fontweight(weight)

    plt.suptitle("Top 5 Cross-System Genes: Hit Cancer Type Profiles\n"
                 "(color = germ layer: green=endoderm, red=mesoderm, blue=ectoderm, purple=neuroectoderm)",
                 fontweight="bold", fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = OUT_DIR / "TANK_crosssystem_top5.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    log(f"  → {out}")


# ══════════════════════════════════════════════════════════════════════════════
# Merge with DepMap annotation if available
# ══════════════════════════════════════════════════════════════════════════════
def merge_depmap(df_scores):
    if not Path(ANNOTATED_PATH).exists():
        log(f"\n  [SKIP] Annotated file not found: {ANNOTATED_PATH}")
        return df_scores

    log(f"\nMerging DepMap annotation from {ANNOTATED_PATH}...")
    ann = pd.read_csv(ANNOTATED_PATH)
    log(f"  Annotated shape: {ann.shape}")
    log(f"  Columns: {list(ann.columns[:10])}")

    # Try to find gene symbol column and DepMap column
    sym_col  = next((c for c in ann.columns if "symbol" in c.lower() or "gene" in c.lower()), None)
    dep_col  = next((c for c in ann.columns if "depmap" in c.lower() or "chronos" in c.lower()
                     or "dep" in c.lower()), None)
    imm_col  = next((c for c in ann.columns if "immune" in c.lower() or "cold" in c.lower()), None)

    log(f"  Gene col: {sym_col}, DepMap col: {dep_col}, Immune col: {imm_col}")

    if sym_col and dep_col:
        ann_sub = ann[[sym_col, dep_col]].dropna()
        ann_sub.columns = ["gene", "depmap_score"]
        df_scores = df_scores.merge(ann_sub, on="gene", how="left")
        n_matched = df_scores.depmap_score.notna().sum()
        log(f"  Matched {n_matched}/{len(df_scores)} genes with DepMap scores")

    if sym_col and imm_col:
        ann_sub2 = ann[[sym_col, imm_col]].dropna()
        ann_sub2.columns = ["gene", "immune_class"]
        df_scores = df_scores.merge(ann_sub2, on="gene", how="left")

    return df_scores


# ══════════════════════════════════════════════════════════════════════════════
# Final ranking with biological interpretation
# ══════════════════════════════════════════════════════════════════════════════
def interpret_results(df_scores):
    log("\n" + "="*60)
    log("BIOLOGICAL INTERPRETATION")
    log("="*60)

    # Top candidates that hit 3+ germ layers
    multi_gl = df_scores[
        (df_scores.n_cancers >= 3) &
        (df_scores.n_germ_layers >= 3)
    ].head(15)

    log(f"\nGenes hitting 3+ germ layers AND 3+ cancer types ({len(multi_gl)} genes):")
    log(f"{'Gene':<20} {'N_cancers':>10} {'N_GL':>6} {'Score':>10} {'Germ layers'}")
    log("-"*65)
    for _, row in multi_gl.iterrows():
        log(f"{row.gene:<20} {row.n_cancers:>10} {int(row.n_germ_layers):>6} "
            f"{row.cross_score:>10.2f}  {row.germ_layers}")

    log("\nInterpretation:")
    log("  Genes hitting all 3+ germ layers cannot be explained by tissue-of-origin.")
    log("  They likely represent:")
    log("    (A) Universal cancer hallmarks (proliferation, metabolism, immune evasion)")
    log("    (B) Developmental programs reactivated across tumor types")
    log("    (C) Novel pan-cancer therapeutic vulnerabilities")
    log("")
    log("  High cross_score + immune COLD = therapeutic target candidate")
    log("  High cross_score + immune HOT  = microenvironment regulator")
    log("")
    log("  Next step: cross-reference top 5 with:")
    log("    1. UniProt protein class (surface? secreted? nuclear?)")
    log("    2. ClinicalTrials.gov (any existing programs?)")
    log("    3. DepMap dependency (which lineages?)")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    log("="*60)
    log("TANK Cross-System Explorer")
    log("Finding genes with unexpectedly distant cancer type co-occurrence")
    log("="*60)

    # Load
    df_raw, binary = load_matrix()

    # Compute cross-system scores
    df_scores = compute_crosssystem_scores(binary)

    # Merge DepMap if available
    df_scores = merge_depmap(df_scores)

    # Save full table
    out_csv = OUT_DIR / "TANK_crosssystem_hits.csv"
    df_scores.to_csv(out_csv, index=False)
    log(f"\nFull table saved: {out_csv}")

    # Figures
    plot_cancer_cooccurrence(binary)
    plot_top_candidates(df_scores, binary)
    plot_top5_deepdive(df_scores, binary)

    # Interpret
    interpret_results(df_scores)

    # Save report
    report_path = OUT_DIR / "TANK_crosssystem_report.txt"
    report_path.write_text("\n".join(REPORT), encoding="utf-8")
    log(f"\nReport saved: {report_path}")
    log("\nDone. Now go look at the top 5 gene names — at least one should surprise you.")
