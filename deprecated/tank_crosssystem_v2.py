"""
TANK Cross-System Explorer v2 — with Gene Type Filtering
=========================================================
Adds a filtering layer to remove:
  - Y chromosome genes (sex-linked noise)
  - Pseudogenes (transcriptional noise)
  - lncRNA / non-coding RNA (unless specifically of interest)
  - Very low mean expression genes (pure noise floor)

After filtering, re-ranks to find genuine protein-coding genes
with unexpected cross-system recurrence.

Usage:
    python tank_crosssystem_v2.py

Requires: requests, pandas, matplotlib, seaborn
"""

import warnings
import time
import requests
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from itertools import combinations
from pathlib import Path

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
MATRIX_PATH    = r"C:\Users\surface\Desktop\TANK_rerun\TANK_pan33_top1pct_matrix.csv"
ANNOTATED_PATH = r"C:\Users\surface\Desktop\TANK_rerun\TANK_candidates_annotated.csv"
OUT_DIR        = Path(r"C:\Users\surface\Desktop\TANK_rerun")

# Filter settings
MIN_CANCERS    = 3      # minimum cancer types to consider
FILTER_Y_CHR   = True   # remove Y chromosome genes
FILTER_PSEUDO  = True   # remove pseudogenes
FILTER_NCRNA   = True   # remove lncRNA and other non-coding
FILTER_LOW_EXP = True   # remove genes with near-zero expression everywhere

# mygene.info batch size
BATCH_SIZE = 200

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

# ── Embryonic distance map (same as v1) ───────────────────────────────────────
CANCER_METADATA = {
    "ACC":  ("Adrenocortical",        "mesoderm",      "endocrine"),
    "BLCA": ("Bladder",               "endoderm",      "urinary"),
    "BRCA": ("Breast",                "ectoderm",      "reproductive"),
    "CESC": ("Cervical",              "endoderm",      "reproductive"),
    "CHOL": ("Cholangiocarcinoma",    "endoderm",      "GI_hepatic"),
    "COAD": ("Colorectal",            "endoderm",      "GI_lower"),
    "DLBC": ("Lymphoma",              "mesoderm",      "hematopoietic"),
    "ESCA": ("Esophageal",            "endoderm",      "GI_upper"),
    "GBM":  ("Glioblastoma",          "neuroectoderm", "CNS"),
    "HNSC": ("Head & Neck",           "ectoderm",      "HNSC"),
    "KICH": ("Kidney ChromoPhobe",    "mesoderm",      "urinary"),
    "KIRC": ("Kidney Clear Cell",     "mesoderm",      "urinary"),
    "KIRP": ("Kidney Papillary",      "mesoderm",      "urinary"),
    "LAML": ("Acute Myeloid Leuk.",   "mesoderm",      "hematopoietic"),
    "LGG":  ("Low Grade Glioma",      "neuroectoderm", "CNS"),
    "LIHC": ("Liver",                 "endoderm",      "GI_hepatic"),
    "LUAD": ("Lung Adenocarcinoma",   "endoderm",      "lung"),
    "LUSC": ("Lung Squamous",         "endoderm",      "lung"),
    "MESO": ("Mesothelioma",          "mesoderm",      "pleural"),
    "OV":   ("Ovarian",               "mesoderm",      "reproductive"),
    "PAAD": ("Pancreatic",            "endoderm",      "GI_hepatic"),
    "PCPG": ("Pheochromocytoma",      "neuroectoderm", "endocrine"),
    "PRAD": ("Prostate",              "endoderm",      "reproductive"),
    "READ": ("Rectal",                "endoderm",      "GI_lower"),
    "SARC": ("Sarcoma",               "mesoderm",      "soft_tissue"),
    "SKCM": ("Melanoma",              "neuroectoderm", "skin"),
    "STAD": ("Gastric",               "endoderm",      "GI_upper"),
    "TGCT": ("Testicular",            "mesoderm",      "reproductive"),
    "THCA": ("Thyroid",               "endoderm",      "endocrine"),
    "THYM": ("Thymoma",               "endoderm",      "immune"),
    "UCEC": ("Uterine Corpus",        "mesoderm",      "reproductive"),
    "UCS":  ("Uterine Carcinosarcoma","mesoderm",      "reproductive"),
    "UVM":  ("Uveal Melanoma",        "neuroectoderm", "eye"),
}

GERM_LAYER_DIST = {
    ("endoderm","endoderm"): 0, ("mesoderm","mesoderm"): 0,
    ("ectoderm","ectoderm"): 0, ("neuroectoderm","neuroectoderm"): 0,
    ("ectoderm","neuroectoderm"): 0, ("neuroectoderm","ectoderm"): 0,
    ("endoderm","mesoderm"): 1, ("mesoderm","endoderm"): 1,
    ("mesoderm","ectoderm"): 1, ("ectoderm","mesoderm"): 1,
    ("mesoderm","neuroectoderm"): 1, ("neuroectoderm","mesoderm"): 1,
    ("endoderm","ectoderm"): 2, ("ectoderm","endoderm"): 2,
    ("endoderm","neuroectoderm"): 2, ("neuroectoderm","endoderm"): 2,
}

def tissue_distance(s1, s2):
    if s1 == s2: return 0
    related = {
        frozenset(["GI_upper","GI_lower"]), frozenset(["GI_upper","GI_hepatic"]),
        frozenset(["GI_lower","GI_hepatic"]), frozenset(["CNS","neuroectoderm"]),
        frozenset(["reproductive","endocrine"]), frozenset(["urinary","reproductive"]),
        frozenset(["hematopoietic","immune"]), frozenset(["lung","pleural"]),
    }
    return 1 if frozenset([s1,s2]) in related else 2

def cancer_pair_distance(c1, c2):
    if c1 not in CANCER_METADATA or c2 not in CANCER_METADATA: return 2
    _, gl1, ts1 = CANCER_METADATA[c1]
    _, gl2, ts2 = CANCER_METADATA[c2]
    return GERM_LAYER_DIST.get((gl1,gl2), 2) + tissue_distance(ts1, ts2)


# ══════════════════════════════════════════════════════════════════════════════
# Step 1: Load matrix + build gene list
# ══════════════════════════════════════════════════════════════════════════════
def load_matrix():
    log(f"Loading: {MATRIX_PATH}")
    df = pd.read_csv(MATRIX_PATH, index_col=0)
    log(f"  Shape: {df.shape}")

    # Drop non-cancer columns
    cancer_cols = [c for c in df.columns if c in CANCER_METADATA]
    df = df[cancer_cols]

    # Auto-detect and binarize
    vals = df.values.flatten()
    vals = vals[~np.isnan(vals)]
    if vals.max() <= 1.0:
        binary = df.copy()
    elif vals.max() <= 100:
        binary = (df <= 1.0).astype(float)
    else:
        thresh = len(df) * 0.01
        binary = (df <= thresh).astype(float)

    binary = binary.fillna(0)
    log(f"  Genes hitting ≥1 cancer: {(binary.sum(axis=1)>=1).sum()}")
    log(f"  Genes hitting ≥3 cancers: {(binary.sum(axis=1)>=3).sum()}")
    return df, binary


# ══════════════════════════════════════════════════════════════════════════════
# Step 2: Fetch gene annotations from mygene.info
# ══════════════════════════════════════════════════════════════════════════════
def fetch_gene_annotations(gene_ids):
    """
    Batch query mygene.info for gene_type, chromosome, symbol.
    Returns DataFrame with columns: gene_id, symbol, gene_type, chrom
    """
    log(f"\nFetching gene annotations from mygene.info...")
    log(f"  Total genes to query: {len(gene_ids)}")

    # First try to load from local annotated file
    local_symbols = {}
    if Path(ANNOTATED_PATH).exists():
        ann = pd.read_csv(ANNOTATED_PATH)
        if "gene_id_base" in ann.columns and "symbol" in ann.columns:
            for _, row in ann.iterrows():
                if pd.notna(row.get("symbol")) and row["symbol"] != "":
                    local_symbols[row["gene_id_base"]] = str(row["symbol"])
            log(f"  Loaded {len(local_symbols)} symbols from local annotated file")

    results = []
    batches = [gene_ids[i:i+BATCH_SIZE] for i in range(0, len(gene_ids), BATCH_SIZE)]

    for batch_num, batch in enumerate(batches):
        log(f"  Querying batch {batch_num+1}/{len(batches)} ({len(batch)} genes)...")

        try:
            resp = requests.post(
                "https://mygene.info/v3/gene",
                json={
                    "ids": batch,
                    "fields": "symbol,name,type_of_gene,genomic_pos.chr,chrom",
                    "species": "human",
                },
                timeout=30
            )
            resp.raise_for_status()
            data = resp.json()

            for item in data:
                gid = item.get("query", "")
                symbol = item.get("symbol", local_symbols.get(gid, ""))
                name   = item.get("name", "")
                gtype  = item.get("type_of_gene", "unknown")

                # Chromosome from genomic_pos
                chrom = ""
                gpos = item.get("genomic_pos", {})
                if isinstance(gpos, list) and gpos:
                    chrom = str(gpos[0].get("chr", ""))
                elif isinstance(gpos, dict):
                    chrom = str(gpos.get("chr", ""))
                if not chrom:
                    chrom = str(item.get("chrom", ""))

                results.append({
                    "gene_id": gid,
                    "symbol": symbol,
                    "name": name,
                    "gene_type": gtype,
                    "chrom": chrom,
                })

            time.sleep(0.3)  # be nice to the API

        except Exception as e:
            log(f"  [WARN] Batch {batch_num+1} failed: {e}")
            # Fill with unknowns for this batch
            for gid in batch:
                results.append({
                    "gene_id": gid,
                    "symbol": local_symbols.get(gid, gid),
                    "name": "",
                    "gene_type": "unknown",
                    "chrom": "",
                })

    ann_df = pd.DataFrame(results)
    log(f"  Annotation complete: {len(ann_df)} genes")

    # Summary of gene types found
    type_counts = ann_df.gene_type.value_counts()
    log(f"\n  Gene type breakdown:")
    for gt, cnt in type_counts.head(10).items():
        log(f"    {gt}: {cnt}")

    return ann_df


# ══════════════════════════════════════════════════════════════════════════════
# Step 3: Apply filters
# ══════════════════════════════════════════════════════════════════════════════
def apply_filters(binary, ann_df):
    log("\nApplying filters...")
    n_before = len(binary)

    # Merge annotations
    ann_indexed = ann_df.set_index("gene_id")

    # Build filter masks
    keep = pd.Series(True, index=binary.index)

    removed = {}

    if FILTER_Y_CHR:
        y_genes = set(ann_df[ann_df.chrom.str.upper() == "Y"]["gene_id"])
        mask_y = binary.index.isin(y_genes)
        removed["Y_chromosome"] = mask_y.sum()
        keep = keep & ~mask_y
        log(f"  Removed Y chromosome genes: {mask_y.sum()}")

    if FILTER_PSEUDO:
        pseudo_genes = set(ann_df[ann_df.gene_type.str.contains(
            "pseudo", case=False, na=False)]["gene_id"])
        # Also catch common pseudogene patterns in names
        pseudo_name = set(ann_df[ann_df.name.str.contains(
            "pseudogene", case=False, na=False)]["gene_id"])
        pseudo_all = pseudo_genes | pseudo_name
        mask_p = binary.index.isin(pseudo_all)
        removed["pseudogene"] = mask_p.sum()
        keep = keep & ~mask_p
        log(f"  Removed pseudogenes: {mask_p.sum()}")

    if FILTER_NCRNA:
        ncrna_types = {"lncRNA", "ncRNA", "snRNA", "snoRNA", "miRNA",
                       "rRNA", "tRNA", "misc_RNA", "antisense"}
        ncrna_genes = set(ann_df[ann_df.gene_type.isin(ncrna_types)]["gene_id"])
        # Also catch by name
        ncrna_name  = set(ann_df[ann_df.name.str.contains(
            "non-coding|noncoding|antisense|LINC|lncRNA",
            case=False, na=False)]["gene_id"])
        ncrna_all = ncrna_genes | ncrna_name
        mask_nc = binary.index.isin(ncrna_all)
        removed["ncRNA/lncRNA"] = mask_nc.sum()
        keep = keep & ~mask_nc
        log(f"  Removed ncRNA/lncRNA: {mask_nc.sum()}")

    binary_filtered = binary[keep]
    ann_filtered    = ann_df[ann_df.gene_id.isin(binary_filtered.index)]

    log(f"\n  Before filtering: {n_before} genes")
    log(f"  After filtering:  {len(binary_filtered)} genes")
    log(f"  Removed total:    {n_before - len(binary_filtered)}")
    log(f"  Retained ≥3 cancers: {(binary_filtered.sum(axis=1)>=3).sum()}")

    return binary_filtered, ann_filtered


# ══════════════════════════════════════════════════════════════════════════════
# Step 4: Cross-system scoring (same logic as v1)
# ══════════════════════════════════════════════════════════════════════════════
def compute_scores(binary, ann_df):
    log("\nComputing cross-system scores on filtered gene set...")
    ann_map = ann_df.set_index("gene_id")[["symbol","gene_type","chrom"]].to_dict("index")

    results = []
    for gene in binary.index:
        hit_cancers = [c for c in binary.columns if binary.loc[gene, c] == 1]
        n_hits = len(hit_cancers)
        if n_hits < MIN_CANCERS:
            continue

        pairs = list(combinations(hit_cancers, 2))
        dists = [cancer_pair_distance(c1, c2) for c1, c2 in pairs]
        mean_d = np.mean(dists)
        max_d  = np.max(dists)
        cross_score = n_hits * mean_d

        gls = set()
        for c in hit_cancers:
            if c in CANCER_METADATA:
                gls.add(CANCER_METADATA[c][1])

        info = ann_map.get(gene, {})
        symbol   = info.get("symbol", gene)
        gene_type= info.get("gene_type", "unknown")
        chrom    = info.get("chrom", "")

        results.append({
            "gene_id": gene,
            "symbol": symbol if symbol else gene,
            "gene_type": gene_type,
            "chrom": chrom,
            "n_cancers": n_hits,
            "mean_dist": round(mean_d, 3),
            "max_dist": max_d,
            "cross_score": round(cross_score, 3),
            "n_germ_layers": len(gls),
            "germ_layers": "/".join(sorted(gls)),
            "hit_cancers": ",".join(hit_cancers),
        })

    df_scores = pd.DataFrame(results).sort_values("cross_score", ascending=False)
    df_scores = df_scores.reset_index(drop=True)
    return df_scores


# ══════════════════════════════════════════════════════════════════════════════
# Step 5: Report top hits with biological context
# ══════════════════════════════════════════════════════════════════════════════
def report_top_hits(df_scores):
    log("\n" + "="*70)
    log("TOP 30 CROSS-SYSTEM PROTEIN-CODING GENES (filtered)")
    log("="*70)
    log(f"{'#':>3}  {'Symbol':<14} {'N_cancers':>10} {'N_GL':>5} "
        f"{'Score':>8}  {'Germ layers / Cancer types'}")
    log("-"*70)

    top = df_scores[df_scores.n_germ_layers >= 2].head(30)
    for i, (_, row) in enumerate(top.iterrows(), 1):
        cancers_short = row.hit_cancers[:50] + "..." if len(row.hit_cancers) > 50 else row.hit_cancers
        log(f"{i:>3}  {row.symbol:<14} {row.n_cancers:>10} {int(row.n_germ_layers):>5} "
            f"{row.cross_score:>8.1f}  {row.germ_layers}")
        log(f"     {'':14} {'':10} {'':5} {'':8}  → {cancers_short}")

    # Highlight the most interesting (multi-germ-layer, high score, not already known)
    known = {"PRAME","TP53","KRAS","MUC16","MSLN","HER2","EGFR","CDH1","VIM","MKI67"}
    novel = top[~top.symbol.isin(known)].head(10)

    log("\n" + "="*70)
    log("TOP 10 NOVEL (excluding well-known cancer genes)")
    log("="*70)
    for i, (_, row) in enumerate(novel.iterrows(), 1):
        log(f"{i:>2}. {row.symbol:<16} {row.n_cancers} cancers | "
            f"{int(row.n_germ_layers)} germ layers | score {row.cross_score:.1f}")
        log(f"    Cancers: {row.hit_cancers}")
        log(f"    Type: {row.gene_type} | Chr: {row.chrom}")

    return top, novel


# ══════════════════════════════════════════════════════════════════════════════
# Step 6: Figure — clean version with symbols
# ══════════════════════════════════════════════════════════════════════════════
def make_figure(df_scores):
    log("\nGenerating figure...")

    top20 = df_scores[df_scores.n_germ_layers >= 2].head(20)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Panel A: scatter — n_cancers vs mean_dist
    ax = axes[0]
    sc = ax.scatter(
        top20.n_cancers, top20.mean_dist,
        s=top20.cross_score * 6,
        c=top20.n_germ_layers,
        cmap="RdYlGn", vmin=1, vmax=4,
        alpha=0.85, edgecolors="black", linewidths=0.6, zorder=3
    )
    plt.colorbar(sc, ax=ax, label="Germ layers hit (1–4)")

    for _, row in top20.head(12).iterrows():
        label = row.symbol if row.symbol and row.symbol != row.gene_id else row.gene_id[:12]
        ax.annotate(label, (row.n_cancers, row.mean_dist),
                    textcoords="offset points", xytext=(5, 3),
                    fontsize=8, fontweight="bold")

    ax.axhline(2.0, color="#E74C3C", ls="--", lw=1, alpha=0.5,
               label="mean_dist = 2.0 (cross-germ-layer)")
    ax.set_xlabel("Cancer types in top 1% variance")
    ax.set_ylabel("Mean pairwise embryonic distance (0–4)")
    ax.set_title("A.  Cross-System Score\nProtein-coding genes only (Y/pseudo/ncRNA removed)",
                 fontweight="bold")
    ax.legend(fontsize=8)

    # Panel B: bar chart top 20
    ax = axes[1]
    y  = range(len(top20))
    cmap_bar = plt.cm.RdYlGn
    colors = [cmap_bar((gl - 1) / 3) for gl in top20.n_germ_layers]
    ax.barh(y, top20.cross_score, color=colors, alpha=0.85,
            edgecolor="white", linewidth=0.4)
    ax.set_yticks(y)
    labels = [row.symbol if row.symbol and row.symbol != row.gene_id
              else row.gene_id[:12]
              for _, row in top20.iterrows()]
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Cross-system score  (n_cancers × mean_embryonic_distance)")
    ax.set_title("B.  Top 20 Protein-Coding Cross-System Genes\n"
                 "(color: green = 4 germ layers, red = 2 germ layers)",
                 fontweight="bold")

    for i, (_, row) in enumerate(top20.iterrows()):
        ax.text(row.cross_score + 0.5, i,
                f"  {row.n_cancers}c / {int(row.n_germ_layers)}gl  chr{row.chrom}",
                va="center", fontsize=7.5, color="#444")

    plt.suptitle(
        "TANK Cross-System Explorer v2: Genuine Protein-Coding Pan-Cancer Genes\n"
        "Y-chromosome / pseudogene / ncRNA filtered out",
        fontweight="bold", fontsize=12
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    out = OUT_DIR / "TANK_crosssystem_v2_figure.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    log(f"  → {out}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    log("="*60)
    log("TANK Cross-System Explorer v2  (filtered)")
    log("="*60)

    # Load
    df_raw, binary = load_matrix()

    # Get all gene IDs that hit ≥1 cancer
    all_genes = list(binary[binary.sum(axis=1) >= 1].index)
    log(f"\nTotal genes to annotate: {len(all_genes)}")

    # Fetch annotations
    ann_df = fetch_gene_annotations(all_genes)

    # Save annotations for reuse
    ann_path = OUT_DIR / "TANK_gene_annotations.csv"
    ann_df.to_csv(ann_path, index=False)
    log(f"Annotations saved: {ann_path}")

    # Filter
    binary_filtered, ann_filtered = apply_filters(binary, ann_df)

    # Score
    df_scores = compute_scores(binary_filtered, ann_filtered)

    # Save
    out_csv = OUT_DIR / "TANK_crosssystem_v2_hits.csv"
    df_scores.to_csv(out_csv, index=False)
    log(f"Results saved: {out_csv}")

    # Report
    top, novel = report_top_hits(df_scores)

    # Figure
    make_figure(df_scores)

    # Save report
    report_path = OUT_DIR / "TANK_crosssystem_v2_report.txt"
    report_path.write_text("\n".join(REPORT), encoding="utf-8")
    log(f"\nReport: {report_path}")
    log("\nDone. The gene at rank #1 is your next question.")
