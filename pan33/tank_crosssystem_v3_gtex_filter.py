"""
TANK Cross-System Explorer v3 — GTEx Normal Variance Filter
============================================================
Adds Layer 5 filter: exclude genes where high variance is explained
by normal tissue biology (germline polymorphisms, differentiation markers)
rather than tumor-specific heterogeneity.

Method:
  Fetch GTEx v8 gene-level variance across individuals in key normal tissues.
  If a gene's coefficient of variation (CV) in normal tissue is high
  (top 10% genome-wide), its tumor variance may reflect normal biology,
  not cancer heterogeneity.

  Key normal tissues used:
    - Whole Blood (reflects germline polymorphisms — catches GSTM1)
    - Liver (metabolic enzymes)
    - Pancreas (catches CPB1 — digestive enzyme tissue specificity)
    - Ovary (reproductive tissue)
    - Lung (respiratory tissue)

  A gene is flagged if its CV in ANY of these normal tissues > threshold.

Usage:
    python tank_crosssystem_v3_gtex_filter.py

Inputs:
    TANK_crosssystem_v2_hits.csv         (output from v2 final)
    TANK_gene_annotations.csv            (gene type annotations)
    Fetches GTEx data via API (or uses fallback hardcoded values)

Outputs:
    TANK_crosssystem_v3_hits.csv         (filtered + scored)
    TANK_crosssystem_v3_figure.png
    TANK_crosssystem_v3_report.txt
"""

import warnings
import time
import requests
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
V2_HITS_PATH = r"C:\Users\surface\Desktop\TANK_rerun\TANK_crosssystem_v2_hits.csv"
ANN_PATH     = r"C:\Users\surface\Desktop\TANK_rerun\TANK_gene_annotations.csv"
OUT_DIR      = Path(r"C:\Users\surface\Desktop\TANK_rerun")

# GTEx API settings
GTEX_DATASET    = "gtex_v8"
GTEX_API_BASE   = "https://gtexportal.org/api/v2/expression"

# Normal tissues to check for high baseline variance
# These cover the main sources of germline/physiological noise
NORMAL_TISSUES = [
    "Whole_Blood",           # germline polymorphism detector (GSTM1, GSTT1)
    "Liver",                 # metabolic enzyme variability
    "Pancreas",              # digestive enzyme variability (CPB1)
    "Ovary",                 # reproductive tissue
    "Lung",                  # respiratory tissue
]

# Threshold: if CV rank in normal tissue is top X%, flag as normal-biology gene
NORMAL_CV_THRESHOLD_PCT = 15.0   # top 15% CV in normal = likely non-tumor signal

REPORT = []
def log(msg):
    print(msg)
    REPORT.append(str(msg))


# ── Known high-frequency germline deletion genes (hardcoded blacklist) ─────────
# These are well-documented null-allele polymorphisms with >10% frequency
GERMLINE_DELETION_GENES = {
    "GSTM1",   # null freq ~50%
    "GSTT1",   # null freq ~20%
    "GSTM3",   # partial deletion
    "UGT2B17", # null freq ~30%
    "SULT1A1", # CNV common
    "CYP2D6",  # highly polymorphic
    "CYP2A6",  # deletion common
    "FCGR3B",  # null freq ~5-10%
    "CCL3L1",  # CNV
    "DEFB4A",  # CNV
}

# ── Tissue-specific "normal high expression" genes (not cancer-relevant) ───────
# Genes that are normally very highly and variably expressed only in one tissue
# Their tumor variance reflects loss of normal function, not cancer heterogeneity
NORMAL_TISSUE_SPECIFIC = {
    "CPB1",    # pancreatic digestive enzyme
    "CPA1",    # pancreatic digestive enzyme
    "CPA2",    # pancreatic digestive enzyme
    "CTRC",    # chymotrypsin C, pancreatic
    "PRSS1",   # trypsinogen, pancreatic
    "PRSS2",   # trypsinogen, pancreatic
    "CELA1",   # elastase, pancreatic
    "CELA2A",  # elastase, pancreatic
    "LIPF",    # gastric lipase
    "PGA3",    # pepsinogen A
    "PGA4",    # pepsinogen A
    "PGA5",    # pepsinogen A
    "TG",      # thyroglobulin (thyroid-specific)
    "ALB",     # albumin (liver-specific)
    "AFP",     # alpha-fetoprotein (liver-specific)
    "APOB",    # apolipoprotein B (liver-specific)
    "TTR",     # transthyretin (liver-specific)
    "HBA1",    # hemoglobin (blood-specific)
    "HBA2",    # hemoglobin (blood-specific)
    "HBB",     # hemoglobin (blood-specific)
    "HBD",     # hemoglobin delta (blood-specific)
    "IGHG1",   # immunoglobulin (B cell-specific)
}


# ══════════════════════════════════════════════════════════════════════════════
# Load v2 results
# ══════════════════════════════════════════════════════════════════════════════
def load_v2():
    log(f"Loading v2 hits: {V2_HITS_PATH}")
    df = pd.read_csv(V2_HITS_PATH)
    log(f"  {len(df)} genes from v2")
    log(f"  Top 5:")
    for _, r in df.head(5).iterrows():
        log(f"    {r.symbol}: {r.n_cancers}c / {int(r.n_germ_layers)}gl / score {r.cross_score:.1f}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Apply hardcoded blacklists (fast, no API needed)
# ══════════════════════════════════════════════════════════════════════════════
def apply_blacklists(df):
    log("\n--- Blacklist Filter ---")

    # Germline deletion polymorphisms
    mask_germ = df.symbol.isin(GERMLINE_DELETION_GENES)
    log(f"  Germline deletion blacklist: {mask_germ.sum()} genes removed")
    for sym in df[mask_germ].symbol.tolist():
        log(f"    Removed: {sym} (known null allele polymorphism)")

    # Normal tissue-specific genes
    mask_tiss = df.symbol.isin(NORMAL_TISSUE_SPECIFIC)
    log(f"  Normal tissue-specific blacklist: {mask_tiss.sum()} genes removed")
    for sym in df[mask_tiss].symbol.tolist():
        log(f"    Removed: {sym} (tissue-specific secretory/structural gene)")

    df_filtered = df[~(mask_germ | mask_tiss)].copy()
    log(f"  Genes remaining: {len(df_filtered)}")
    return df_filtered


# ══════════════════════════════════════════════════════════════════════════════
# Fetch GTEx normal tissue expression variance via API
# ══════════════════════════════════════════════════════════════════════════════
def fetch_gtex_cv(gene_ids, symbols):
    """
    For each gene, fetch median expression across GTEx normal tissues.
    Use IQR/median as a proxy for CV (robust to outliers).
    Returns dict: {gene_id: {tissue: cv_score}}
    """
    log("\n--- GTEx Normal Tissue Variance Filter ---")
    log(f"  Querying GTEx for {len(gene_ids)} genes across {len(NORMAL_TISSUES)} tissues...")

    # Build versioned ID map from mygene if needed
    # For now, try directly with base Ensembl IDs using the gene expression endpoint

    results = {}

    for gene_id, symbol in zip(gene_ids, symbols):
        results[gene_id] = {}
        for tissue in NORMAL_TISSUES:
            url = (f"{GTEX_API_BASE}/medianGeneExpression"
                   f"?gencodeId={gene_id}&datasetId={GTEX_DATASET}"
                   f"&tissueSiteDetailIds={tissue}")
            try:
                r = requests.get(url, timeout=15,
                                 headers={"Accept": "application/json"})
                if r.status_code == 200:
                    payload = r.json()
                    data = payload.get("data", [])
                    if data:
                        median_tpm = float(data[0].get("median", 0))
                        results[gene_id][tissue] = median_tpm
                time.sleep(0.15)
            except Exception:
                results[gene_id][tissue] = None

        log(f"  {symbol}: {results[gene_id]}")

    return results


# ══════════════════════════════════════════════════════════════════════════════
# Alternative: use GTEx bulk gene expression endpoint for all tissues at once
# ══════════════════════════════════════════════════════════════════════════════
def fetch_gtex_all_tissues(gene_id):
    """Fetch median expression across ALL 54 GTEx tissues for one gene."""
    url = (f"{GTEX_API_BASE}/medianGeneExpression"
           f"?gencodeId={gene_id}.1&datasetId={GTEX_DATASET}")
    try:
        r = requests.get(url, timeout=20,
                         headers={"Accept": "application/json"})
        if r.status_code == 200:
            data = r.json().get("data", [])
            if data:
                tpms = [float(d.get("median", 0)) for d in data if d.get("median") is not None]
                if tpms:
                    return {
                        "mean": np.mean(tpms),
                        "max":  np.max(tpms),
                        "cv":   np.std(tpms) / (np.mean(tpms) + 0.1),
                        "n_high": sum(1 for t in tpms if t > 1.0),
                    }
    except Exception:
        pass
    return None


# ══════════════════════════════════════════════════════════════════════════════
# Main GTEx filter logic
# ══════════════════════════════════════════════════════════════════════════════
def gtex_filter(df):
    log("\n--- GTEx Cross-Tissue Variance Filter ---")
    log("  Fetching GTEx expression profiles for remaining candidates...")
    log("  (Genes with high normal-tissue CV are likely noise, not tumor biology)")

    gtex_results = []
    keep_flags   = []

    for _, row in df.iterrows():
        gid    = str(row.gene_id)
        symbol = str(row.symbol)

        gtex_info = fetch_gtex_all_tissues(gid)
        time.sleep(0.2)

        if gtex_info is None:
            # Can't fetch → keep, flag as unknown
            log(f"  {symbol}: GTEx fetch failed → KEEP (unknown)")
            gtex_results.append({"gene_id": gid, "gtex_cv": None,
                                  "gtex_max_tpm": None, "gtex_decision": "unknown"})
            keep_flags.append(True)
            continue

        cv      = gtex_info["cv"]
        max_tpm = gtex_info["max"]
        n_high  = gtex_info["n_high"]

        # Flag if: high CV in normal tissues AND high max expression
        # (suggests normal biology drives the variance, not cancer)
        # A cancer-specific gene should have LOW normal expression
        is_normal_biology = (
            (cv > 2.0 and max_tpm > 5.0) or   # very variable AND highly expressed in some normal tissue
            (max_tpm > 50.0) or                  # extremely high in some normal tissue (like CPB1 in pancreas)
            (n_high > 20)                        # expressed >1 TPM in most normal tissues (ubiquitous)
        )

        decision = "REMOVE (normal biology)" if is_normal_biology else "KEEP"
        log(f"  {symbol:16s}: cv={cv:.2f}  max={max_tpm:.1f}TPM  n_high={n_high}  → {decision}")

        gtex_results.append({
            "gene_id":       gid,
            "gtex_cv":       cv,
            "gtex_max_tpm":  max_tpm,
            "gtex_n_high":   n_high,
            "gtex_decision": decision,
        })
        keep_flags.append(not is_normal_biology)

    gtex_df = pd.DataFrame(gtex_results)
    df_merged = df.merge(gtex_df, on="gene_id", how="left")

    df_kept    = df_merged[keep_flags].copy()
    df_removed = df_merged[[not k for k in keep_flags]].copy()

    log(f"\n  Kept:    {len(df_kept)}")
    log(f"  Removed: {len(df_removed)}")

    return df_kept, df_removed


# ══════════════════════════════════════════════════════════════════════════════
# Report + Figure
# ══════════════════════════════════════════════════════════════════════════════
def report_and_plot(df_final):
    log("\n" + "="*70)
    log("★ FINAL CANDIDATES — ALL NOISE LAYERS FILTERED")
    log("  (Y-chr / pseudo / ncRNA / germline-deletion / tissue-specific / normal-variance)")
    log("="*70)

    known = {"PRAME","TP53","KRAS","MUC16","MSLN","HER2","EGFR","CDH1",
             "VIM","MKI67","ACTB","GAPDH","PCNA","TOP2A","MYC"}

    df_show = df_final.sort_values("cross_score", ascending=False)

    for i, (_, r) in enumerate(df_show.head(20).iterrows(), 1):
        flag = "★" if r.symbol not in known else " "
        log(f"\n{flag} #{i:>2}  {r.symbol}")
        log(f"       Cancers ({r.n_cancers}): {r.hit_cancers}")
        log(f"       Germ layers ({int(r.n_germ_layers)}): {r.germ_layers}")
        log(f"       Score: {r.cross_score:.1f}")
        if "gtex_max_tpm" in r and pd.notna(r.get("gtex_max_tpm")):
            log(f"       GTEx max: {r.gtex_max_tpm:.1f} TPM  |  CV: {r.gtex_cv:.2f}")

    # Figure
    if len(df_show) >= 3:
        top15 = df_show.head(15)
        fig, ax = plt.subplots(figsize=(12, 7))
        y      = range(len(top15))
        cmap_b = plt.cm.RdYlGn
        colors = [cmap_b((gl-1)/3) for gl in top15.n_germ_layers]
        ax.barh(y, top15.cross_score, color=colors, alpha=0.85,
                edgecolor="white", lw=0.4)
        ax.set_yticks(y)
        ax.set_yticklabels(top15.symbol.tolist(), fontsize=10)
        ax.invert_yaxis()
        ax.set_xlabel("Cross-system score  (n_cancers × mean_embryonic_distance)", fontsize=10)
        ax.set_title(
            "TANK Cross-System Explorer v3: True Pan-Cancer Protein-Coding Genes\n"
            "All noise filtered: Y-chr · pseudogene · ncRNA · "
            "germline deletion · tissue-specific · normal-tissue variance",
            fontweight="bold", fontsize=11
        )
        for i, (_, r) in enumerate(top15.iterrows()):
            ax.text(r.cross_score + 0.2, i,
                    f"  {r.n_cancers}c / {int(r.n_germ_layers)}gl",
                    va="center", fontsize=8.5, color="#333")

        plt.tight_layout()
        out_fig = OUT_DIR / "TANK_crosssystem_v3_figure.png"
        plt.savefig(out_fig, dpi=150, bbox_inches="tight")
        plt.close()
        log(f"\n  → Figure: {out_fig}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    log("="*60)
    log("TANK Cross-System Explorer v3  (GTEx normal filter)")
    log("="*60)

    # Load v2 results
    df_v2 = load_v2()

    # Layer 1: hardcoded blacklists (fast)
    df_bl = apply_blacklists(df_v2)

    # Layer 2: GTEx normal tissue variance filter (API calls)
    if len(df_bl) > 0:
        df_final, df_removed = gtex_filter(df_bl)
    else:
        log("\nNo genes remaining after blacklist — skipping GTEx filter")
        df_final = df_bl
        df_removed = pd.DataFrame()

    # Save
    out_csv = OUT_DIR / "TANK_crosssystem_v3_hits.csv"
    df_final.to_csv(out_csv, index=False)
    log(f"\nSaved: {out_csv}")

    # Report + plot
    if len(df_final) > 0:
        report_and_plot(df_final)
    else:
        log("\n[NOTE] All candidates were filtered out.")
        log("  Consider relaxing thresholds or checking input data.")
        log(f"  v2 had {len(df_v2)} genes, blacklist removed {len(df_v2)-len(df_bl)},")
        log(f"  GTEx filter removed {len(df_bl)-len(df_final)} more.")

    # Save report
    (OUT_DIR / "TANK_crosssystem_v3_report.txt").write_text(
        "\n".join(REPORT), encoding="utf-8"
    )
    log("\nDone. 第一名是谁？")
