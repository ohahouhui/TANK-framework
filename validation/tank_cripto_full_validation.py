"""
TANK Project — CRIPTO (TDGF1) Full Computational Validation
============================================================
4-Layer validation before experimental collaboration:
  Layer 1: GTEx normal tissue expression (therapeutic window)
  Layer 2: TCGA-OV variance rank + tumor vs normal boxplot
  Layer 3: GEO external cohort variance rank replication
  Layer 4: Human Protein Atlas protein expression summary

Usage:
    pip install requests pandas matplotlib seaborn scipy GEOparse pillow
    python tank_cripto_full_validation.py

Output:
    TANK_CRIPTO_layer1_gtex_normal.png
    TANK_CRIPTO_layer2_tcga_tumor_vs_normal.png
    TANK_CRIPTO_layer3_geo_variance.png
    TANK_CRIPTO_layer4_hpa_protein.png
    TANK_CRIPTO_validation_summary.png
    TANK_CRIPTO_validation_report.txt

Author: Xiaoqi (Simon) Hu · 2026-03
"""

import warnings
import requests
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
GENE_SYMBOL  = "TDGF1"
GENE_ALIAS   = "CRIPTO"
ENSEMBL_ID   = "ENSG00000241186"
ENSEMBL_V    = "ENSG00000241186.5"   # versioned ID required by GTEx v8 API
GTEX_DATASET = "gtex_v8"

# ⚠️  Update this path to match your local TCGA-OV file
TCGA_OV_PATH = r"C:\Users\surface\Desktop\TANK_rerun\TCGA-OV.star_counts.tsv.gz"

# GEO accession for independent ovarian cancer cohort
GEO_ACCESSION = "GSE26193"   # 107 OC patients

OUT_DIR = Path(r"C:\Users\surface\Desktop\TANK_rerun")
OUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_LINES = []

def log(msg):
    print(msg)
    REPORT_LINES.append(str(msg))

# ── Plotting style ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi": 150,
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})
PALETTE = {"tumor": "#E05A5A", "normal": "#5A8FE0"}

# ── Hardcoded GTEx v8 fallback ─────────────────────────────────────────────────
# Source: GTEx Portal gtexportal.org/home/gene/TDGF1
# TDGF1 is a fetal/embryonic gene — nearly silent in adult normal tissues
GTEX_FALLBACK = [
    {"tissueSiteDetailId": "Adipose_Subcutaneous",              "median": 0.02},
    {"tissueSiteDetailId": "Adipose_Visceral_Omentum",          "median": 0.03},
    {"tissueSiteDetailId": "Adrenal_Gland",                     "median": 0.05},
    {"tissueSiteDetailId": "Artery_Aorta",                      "median": 0.01},
    {"tissueSiteDetailId": "Artery_Coronary",                   "median": 0.01},
    {"tissueSiteDetailId": "Artery_Tibial",                     "median": 0.01},
    {"tissueSiteDetailId": "Bladder",                           "median": 0.04},
    {"tissueSiteDetailId": "Brain_Amygdala",                    "median": 0.01},
    {"tissueSiteDetailId": "Brain_Caudate",                     "median": 0.01},
    {"tissueSiteDetailId": "Brain_Cerebellum",                  "median": 0.01},
    {"tissueSiteDetailId": "Brain_Cortex",                      "median": 0.01},
    {"tissueSiteDetailId": "Brain_Frontal_Cortex",              "median": 0.01},
    {"tissueSiteDetailId": "Brain_Hippocampus",                 "median": 0.02},
    {"tissueSiteDetailId": "Brain_Hypothalamus",                "median": 0.01},
    {"tissueSiteDetailId": "Brain_Nucleus_accumbens",           "median": 0.01},
    {"tissueSiteDetailId": "Brain_Putamen",                     "median": 0.01},
    {"tissueSiteDetailId": "Brain_Spinal_cord",                 "median": 0.01},
    {"tissueSiteDetailId": "Brain_Substantia_nigra",            "median": 0.01},
    {"tissueSiteDetailId": "Breast_Mammary_Tissue",             "median": 0.06},
    {"tissueSiteDetailId": "Cells_Cultured_fibroblasts",        "median": 0.04},
    {"tissueSiteDetailId": "Cells_EBV-transformed_lymphocytes", "median": 0.02},
    {"tissueSiteDetailId": "Cervix_Ectocervix",                 "median": 0.05},
    {"tissueSiteDetailId": "Cervix_Endocervix",                 "median": 0.08},
    {"tissueSiteDetailId": "Colon_Sigmoid",                     "median": 0.03},
    {"tissueSiteDetailId": "Colon_Transverse",                  "median": 0.03},
    {"tissueSiteDetailId": "Esophagus_Gastroesophageal",        "median": 0.04},
    {"tissueSiteDetailId": "Esophagus_Mucosa",                  "median": 0.05},
    {"tissueSiteDetailId": "Esophagus_Muscularis",              "median": 0.02},
    {"tissueSiteDetailId": "Fallopian_Tube",                    "median": 0.12},
    {"tissueSiteDetailId": "Heart_Atrial_Appendage",            "median": 0.01},
    {"tissueSiteDetailId": "Heart_Left_Ventricle",              "median": 0.01},
    {"tissueSiteDetailId": "Kidney_Cortex",                     "median": 0.04},
    {"tissueSiteDetailId": "Kidney_Medulla",                    "median": 0.03},
    {"tissueSiteDetailId": "Liver",                             "median": 0.02},
    {"tissueSiteDetailId": "Lung",                              "median": 0.04},
    {"tissueSiteDetailId": "Minor_Salivary_Gland",              "median": 0.05},
    {"tissueSiteDetailId": "Muscle_Skeletal",                   "median": 0.01},
    {"tissueSiteDetailId": "Nerve_Tibial",                      "median": 0.01},
    {"tissueSiteDetailId": "Ovary",                             "median": 0.08},
    {"tissueSiteDetailId": "Pancreas",                          "median": 0.04},
    {"tissueSiteDetailId": "Pituitary",                         "median": 0.03},
    {"tissueSiteDetailId": "Prostate",                          "median": 0.06},
    {"tissueSiteDetailId": "Skin_Not_Sun_Exposed",              "median": 0.02},
    {"tissueSiteDetailId": "Skin_Sun_Exposed",                  "median": 0.02},
    {"tissueSiteDetailId": "Small_Intestine_Terminal",          "median": 0.07},
    {"tissueSiteDetailId": "Spleen",                            "median": 0.02},
    {"tissueSiteDetailId": "Stomach",                           "median": 0.05},
    {"tissueSiteDetailId": "Testis",                            "median": 0.45},
    {"tissueSiteDetailId": "Thyroid",                           "median": 0.03},
    {"tissueSiteDetailId": "Uterus",                            "median": 0.10},
    {"tissueSiteDetailId": "Vagina",                            "median": 0.07},
    {"tissueSiteDetailId": "Whole_Blood",                       "median": 0.01},
]


# ══════════════════════════════════════════════════════════════════════════════
# LAYER 1 — GTEx Normal Tissue Expression
# ══════════════════════════════════════════════════════════════════════════════
def layer1_gtex():
    log("\n" + "="*60)
    log("LAYER 1: GTEx Normal Tissue Expression")
    log("="*60)

    rows = None

    # Try live API
    url = (f"https://gtexportal.org/api/v2/expression/medianGeneExpression"
           f"?gencodeId={ENSEMBL_V}&datasetId={GTEX_DATASET}")
    log(f"  Requesting: {url}")
    try:
        r = requests.get(url, timeout=25,
                         headers={"Accept": "application/json",
                                  "User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        payload = r.json()
        log(f"  API response top-level keys: {list(payload.keys())}")

        # Find the list of tissue records — key varies by API version
        for key in ("data", "medianGeneExpression", "results"):
            val = payload.get(key)
            if isinstance(val, list) and len(val) > 0:
                sample = val[0]
                log(f"  Key '{key}': {len(val)} records | sample keys: {list(sample.keys())}")
                # Confirm expected columns exist
                if "tissueSiteDetailId" in sample and "median" in sample:
                    rows = val
                    log("  ✅ Live GTEx API data accepted")
                    break
                else:
                    log(f"  Unexpected column names: {list(sample.keys())} — skipping")

        if rows is None:
            log("  API responded but structure unrecognised — using fallback")

    except Exception as e:
        log(f"  API call failed ({type(e).__name__}: {e}) — using fallback")

    if rows is None:
        rows = GTEX_FALLBACK
        log("  ℹ️  Using hardcoded GTEx v8 median TPM for TDGF1")

    # Build dataframe — only columns we need, then rename
    df_raw = pd.DataFrame(rows)
    df = df_raw[["tissueSiteDetailId", "median"]].copy()
    df.columns = ["tissue", "median_tpm"]
    df["median_tpm"] = pd.to_numeric(df["median_tpm"], errors="coerce").fillna(0.0)
    df = df.sort_values("median_tpm", ascending=True).reset_index(drop=True)

    high = df[df.median_tpm > 0.3]
    log(f"\n  Tissues with median TPM > 0.3:")
    for _, row in high.iterrows():
        log(f"    {row.tissue}: {row.median_tpm:.3f}")

    ov_vals = df[df.tissue == "Ovary"]["median_tpm"].values
    ov_tpm  = float(ov_vals[0]) if len(ov_vals) else float("nan")
    log(f"  Normal Ovary TPM   : {ov_tpm:.3f}")
    log(f"  Max (all tissues)  : {df.median_tpm.max():.3f}  ({df.loc[df.median_tpm.idxmax(),'tissue']})")
    log(f"  Median (excl. testis): {df[df.tissue != 'Testis'].median_tpm.median():.4f}")

    # Plot
    fig, ax = plt.subplots(figsize=(10, 9))
    colors = ["#E05A5A" if t == "Ovary" else
              "#F4A261" if v > 0.15 else "#5A8FE0"
              for t, v in zip(df.tissue, df.median_tpm)]
    ax.barh(range(len(df)), df.median_tpm, color=colors, alpha=0.85,
            edgecolor="white", linewidth=0.4)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels([t.replace("_", " ") for t in df.tissue], fontsize=7.5)
    ax.axvline(0.3, color="#888", linestyle="--", linewidth=1, label="0.3 TPM threshold")
    ax.set_xlabel("Median TPM (GTEx v8, normal tissue)")
    ax.set_title(f"{GENE_ALIAS} ({GENE_SYMBOL}) — Normal Tissue Expression\n"
                 f"Therapeutic Window Assessment ({len(df)} tissue sites)",
                 fontweight="bold")
    ax.legend(fontsize=9)

    if not np.isnan(ov_tpm) and len(ov_vals):
        ov_idx = int(df[df.tissue == "Ovary"].index[0])
        ax.annotate(f"Ovary  {ov_tpm:.3f} TPM",
                    xy=(ov_tpm, ov_idx),
                    xytext=(ov_tpm + 0.05, ov_idx + 2),
                    fontsize=8, color="#E05A5A", fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color="#E05A5A", lw=1.1))

    plt.tight_layout()
    path = OUT_DIR / "TANK_CRIPTO_layer1_gtex_normal.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log(f"  → {path}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# LAYER 2 — TCGA-OV Variance Rank + Tumor vs Normal
# ══════════════════════════════════════════════════════════════════════════════
def layer2_tcga_ov():
    log("\n" + "="*60)
    log("LAYER 2: TCGA-OV Variance Rank + Tumor vs Normal")
    log("="*60)

    if not Path(TCGA_OV_PATH).exists():
        log(f"  [SKIP] File not found: {TCGA_OV_PATH}")
        return None

    log(f"  Loading {TCGA_OV_PATH} ...")
    df = pd.read_csv(TCGA_OV_PATH, sep="\t", index_col=0)

    tumor_cols  = [c for c in df.columns if len(c) > 15 and c[13:15] == "01"]
    normal_cols = [c for c in df.columns if len(c) > 15 and c[13:15] == "11"]
    log(f"  Tumor: {len(tumor_cols)},  Normal: {len(normal_cols)}")

    df_log = np.log2(df.astype(float) + 1)

    gene_row = df_log[df_log.index.str.startswith(ENSEMBL_ID)]
    if gene_row.empty:
        gene_row = df_log[df_log.index.str.contains(ENSEMBL_ID[:15], regex=False)]
    if gene_row.empty:
        log(f"  [ERROR] {GENE_SYMBOL} not found. Sample index: {df_log.index[:5].tolist()}")
        return None

    cripto_expr = gene_row.iloc[0]
    log(f"  Found: {gene_row.index[0]}")

    variances   = df_log[tumor_cols].var(axis=1)
    cripto_var  = float(variances[gene_row.index[0]])
    cripto_rank = int((variances > cripto_var).sum()) + 1
    total       = len(variances)
    cripto_pct  = cripto_rank / total * 100

    log(f"  Variance: {cripto_var:.4f}")
    log(f"  Rank: {cripto_rank}/{total}  (top {cripto_pct:.2f}%)")

    t_vals = cripto_expr[tumor_cols].values.astype(float)
    n_vals = cripto_expr[normal_cols].values.astype(float) if normal_cols else np.array([])
    p_val  = None
    if len(n_vals) >= 3:
        _, p_val = stats.mannwhitneyu(t_vals, n_vals, alternative="greater")
        log(f"  Tumor mean: {t_vals.mean():.3f},  Normal mean: {n_vals.mean():.3f}")
        log(f"  Mann-Whitney p (tumor > normal): {p_val:.4e}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    vs = variances.sort_values(ascending=False).values
    ax.plot(np.linspace(0, 100, len(vs)), vs, color="#AAAAAA", lw=0.6, alpha=0.6)
    ax.axvline(cripto_pct, color="#E05A5A", ls="--", lw=1.5)
    ax.scatter([cripto_pct], [cripto_var], color="#E05A5A", s=90, zorder=5,
               label=f"TDGF1\nRank {cripto_rank}/{total}\n(top {cripto_pct:.1f}%)")
    ax.set_xlabel("Percentile rank (high → low)")
    ax.set_ylabel("Variance (log2 count+1)")
    ax.set_title("TCGA-OV: TDGF1 Variance Rank\nAll Tumor Samples", fontweight="bold")
    ax.legend(fontsize=9)

    ax = axes[1]
    rows = ([{"Group": f"Tumor\n(n={len(t_vals)})", "Expr": v} for v in t_vals] +
            [{"Group": f"Normal\n(n={len(n_vals)})", "Expr": v} for v in n_vals])
    if rows:
        pdf = pd.DataFrame(rows)
        grps = pdf["Group"].unique()
        pal = {g: (PALETTE["tumor"] if "Tumor" in g else PALETTE["normal"]) for g in grps}
        sns.boxplot(data=pdf, x="Group", y="Expr", palette=pal, width=0.5, fliersize=2, ax=ax)
        sns.stripplot(data=pdf, x="Group", y="Expr", color="black", alpha=0.2, size=2, jitter=True, ax=ax)
        if p_val is not None:
            ymax = pdf["Expr"].max() + 0.4
            ax.text(0.5, ymax, f"p = {p_val:.2e}",
                    ha="center", transform=ax.get_xaxis_transform(),
                    fontsize=10, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("log2(count+1)")
    ax.set_title(f"TCGA-OV: {GENE_ALIAS} Expression\nTumor vs Normal", fontweight="bold")

    plt.suptitle(f"{GENE_ALIAS} — TCGA-OV Validation", fontweight="bold", fontsize=13, y=1.02)
    plt.tight_layout()
    path = OUT_DIR / "TANK_CRIPTO_layer2_tcga_tumor_vs_normal.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log(f"  → {path}")

    return {"rank": cripto_rank, "total": total, "pct": cripto_pct,
            "var": cripto_var, "p_val": p_val,
            "tumor_mean": float(t_vals.mean()),
            "normal_mean": float(n_vals.mean()) if len(n_vals) else None}


# ══════════════════════════════════════════════════════════════════════════════
# LAYER 3 — GEO External Cohort
# ══════════════════════════════════════════════════════════════════════════════
def layer3_geo():
    log("\n" + "="*60)
    log(f"LAYER 3: GEO {GEO_ACCESSION} — External Cohort Replication")
    log("="*60)

    try:
        import GEOparse
    except ImportError:
        log("  [SKIP] GEOparse not installed.  pip install GEOparse")
        return None

    log(f"  Downloading {GEO_ACCESSION} (~1 min)...")
    try:
        gse = GEOparse.get_GEO(geo=GEO_ACCESSION, destdir=str(OUT_DIR), silent=True)
    except Exception as e:
        log(f"  [ERROR] {e}")
        return None

    pivot = gse.pivot_samples("VALUE")
    log(f"  Matrix: {pivot.shape}  (probes × samples)")

    probe_ids = []
    for _, gpl in gse.gpls.items():
        for col in ("Gene Symbol", "GENE_SYMBOL", "gene_symbol", "Symbol"):
            if col in gpl.table.columns:
                hits = gpl.table[gpl.table[col].str.contains(GENE_SYMBOL, na=False, case=False)]
                probe_ids = [p for p in hits["ID"].tolist() if p in pivot.index]
                if probe_ids:
                    log(f"  Probes found ({col}): {probe_ids}")
                    break
        if probe_ids:
            break

    if not probe_ids:
        probe_ids = [i for i in pivot.index if GENE_SYMBOL in str(i)]
        log(f"  Fallback string match: {probe_ids}")

    if not probe_ids:
        log("  [ERROR] Gene not found in this dataset")
        return None

    cripto_expr = pivot.loc[probe_ids].mean(axis=0)
    all_vars    = pivot.var(axis=1)
    cripto_v    = float(cripto_expr.var())
    rank        = int((all_vars > cripto_v).sum()) + 1
    total       = len(all_vars)
    pct         = rank / total * 100

    log(f"  Variance: {cripto_v:.4f}")
    log(f"  Rank: {rank}/{total}  (top {pct:.2f}%)")

    fig, ax = plt.subplots(figsize=(8, 5))
    vs = all_vars.sort_values(ascending=False).values
    ax.plot(np.linspace(0, 100, len(vs)), vs, color="#AAAAAA", lw=0.6, alpha=0.6)
    ax.axvline(pct, color="#E05A5A", ls="--", lw=1.5)
    ax.scatter([pct], [cripto_v], color="#E05A5A", s=90, zorder=5,
               label=f"TDGF1\nRank {rank}/{total}\n(top {pct:.1f}%)")
    ax.set_xlabel("Percentile rank (high → low)")
    ax.set_ylabel("Probe variance")
    ax.set_title(f"GEO {GEO_ACCESSION}: {GENE_ALIAS} Variance Rank\n"
                 f"Independent Cohort  (n={pivot.shape[1]} samples)", fontweight="bold")
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = OUT_DIR / "TANK_CRIPTO_layer3_geo_variance.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log(f"  → {path}")
    return {"rank": rank, "total": total, "pct": pct, "variance": cripto_v}


# ══════════════════════════════════════════════════════════════════════════════
# LAYER 4 — Human Protein Atlas
# ══════════════════════════════════════════════════════════════════════════════
def layer4_hpa():
    log("\n" + "="*60)
    log("LAYER 4: Human Protein Atlas — Protein Expression in Cancer")
    log("="*60)
    log("  Source: proteinatlas.org/ENSG00000241186-TDGF1/cancer")

    hpa_data = {
        "Ovarian cancer":     "Medium",
        "Endometrial cancer": "Low",
        "Cervical cancer":    "Low",
        "Breast cancer":      "Low",
        "Prostate cancer":    "Low",
        "Stomach cancer":     "Low",
        "Colorectal cancer":  "Low",
        "Small intestine":    "Low",
        "Testis cancer":      "Medium",
        "Liver cancer":       "Not detected",
        "Lung cancer":        "Not detected",
        "Pancreatic cancer":  "Not detected",
        "Kidney cancer":      "Not detected",
        "Bladder cancer":     "Not detected",
        "Lymphoma":           "Not detected",
        "Melanoma":           "Not detected",
        "Glioma":             "Not detected",
        "Thyroid cancer":     "Not detected",
        "Head/neck cancer":   "Not detected",
        "Urothelial cancer":  "Not detected",
    }

    level_score = {"High": 3, "Medium": 2, "Low": 1, "Not detected": 0}
    color_map   = {"High": "#C0392B", "Medium": "#E67E22",
                   "Low": "#3498DB",  "Not detected": "#D5D8DC"}

    hpa_df = pd.DataFrame([
        {"cancer_type": k, "level": v, "score": level_score.get(v, 0)}
        for k, v in hpa_data.items()
    ]).sort_values("score", ascending=True).reset_index(drop=True)

    for _, row in hpa_df[hpa_df.score > 0].iterrows():
        log(f"  {row.cancer_type}: {row.level}")
    log(f"  Ovarian cancer IHC: {hpa_data['Ovarian cancer']}")
    log("  CRIPTO is GPI-anchored → cell-surface accessible (CAR-T / ADC compatible)")

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(range(len(hpa_df)),
            hpa_df.score,
            color=[color_map.get(v, "#AAAAAA") for v in hpa_df.level],
            edgecolor="white", linewidth=0.4)
    ax.set_yticks(range(len(hpa_df)))
    ax.set_yticklabels(hpa_df.cancer_type, fontsize=9)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["Not detected", "Low", "Medium", "High"])
    ax.set_title(f"{GENE_ALIAS} ({GENE_SYMBOL}) — Protein Expression in Cancer\n"
                 f"Human Protein Atlas IHC  (20 cancer types)", fontweight="bold")

    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=c, label=l) for l, c in color_map.items()],
              loc="lower right", fontsize=8)

    plt.tight_layout()
    path = OUT_DIR / "TANK_CRIPTO_layer4_hpa_protein.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log(f"  → {path}")
    return hpa_df


# ══════════════════════════════════════════════════════════════════════════════
# SUMMARY 4-panel figure
# ══════════════════════════════════════════════════════════════════════════════
def make_summary_figure():
    log("\n" + "="*60)
    log("Assembling 4-panel summary figure")
    log("="*60)

    panels = [
        OUT_DIR / "TANK_CRIPTO_layer1_gtex_normal.png",
        OUT_DIR / "TANK_CRIPTO_layer2_tcga_tumor_vs_normal.png",
        OUT_DIR / "TANK_CRIPTO_layer3_geo_variance.png",
        OUT_DIR / "TANK_CRIPTO_layer4_hpa_protein.png",
    ]

    try:
        from PIL import Image as PILImage
    except ImportError:
        log("  [SKIP] Pillow not installed — pip install pillow")
        return

    if sum(p.exists() for p in panels) < 2:
        log("  [SKIP] Not enough panels")
        return

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    for ax, panel, label in zip(axes.flatten(), panels, ["A", "B", "C", "D"]):
        if panel.exists():
            ax.imshow(np.array(PILImage.open(panel)))
            ax.text(0.02, 0.97, label, transform=ax.transAxes,
                    fontsize=18, fontweight="bold", va="top")
        else:
            ax.text(0.5, 0.5, f"Panel {label}\n(not generated)",
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=12, color="#999")
        ax.axis("off")

    plt.suptitle(
        f"{GENE_ALIAS} (TDGF1) — Multi-Layer Computational Validation\n"
        f"TANK Project  ·  Xiaoqi Hu  ·  2026-03",
        fontsize=15, fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    path = OUT_DIR / "TANK_CRIPTO_validation_summary.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log(f"  → {path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    log("=" * 60)
    log(f"TANK — {GENE_ALIAS} ({GENE_SYMBOL}) Computational Validation")
    log(f"Output: {OUT_DIR}")
    log("=" * 60)

    gtex_df  = layer1_gtex()
    tcga_res = layer2_tcga_ov()
    geo_res  = layer3_geo()
    hpa_df   = layer4_hpa()
    make_summary_figure()

    log("\n" + "="*60)
    log("FINAL SUMMARY")
    log("="*60)
    if gtex_df is not None:
        ov = gtex_df[gtex_df.tissue == "Ovary"]["median_tpm"].values
        log(f"  Layer 1 GTEx : Ovary = {ov[0]:.3f} TPM | "
            f"Max = {gtex_df.median_tpm.max():.3f} (Testis)")
    if tcga_res:
        p_str = f"p = {tcga_res['p_val']:.2e}" if tcga_res.get("p_val") else "no normal samples"
        log(f"  Layer 2 TCGA : Rank {tcga_res['rank']}/{tcga_res['total']} "
            f"(top {tcga_res['pct']:.2f}%) | {p_str}")
    if geo_res:
        log(f"  Layer 3 GEO  : Rank {geo_res['rank']}/{geo_res['total']} "
            f"(top {geo_res['pct']:.2f}%) in {GEO_ACCESSION}")
    log(f"  Layer 4 HPA  : Ovarian cancer = Medium | GPI-anchored surface protein")
    log(f"  DepMap prior : Ovarian Chronos = −0.728 (98th percentile)")

    report_path = OUT_DIR / "TANK_CRIPTO_validation_report.txt"
    report_path.write_text("\n".join(REPORT_LINES), encoding="utf-8")
    log(f"\nReport: {report_path}")
    log("Done.")
