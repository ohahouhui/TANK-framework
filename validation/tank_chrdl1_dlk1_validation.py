"""
TANK 新候选验证：CHRDL1 + DLK1
================================
发育相关、管线空白、COLD候选的四维验证
输出：
  TANK_CHRDL1_validation.png
  TANK_DLK1_validation.png
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from pathlib import Path

CANDIDATES = {
    "CHRDL1": {
        "ensembl":    "ENSG00000101938",
        "depmap_sym": "CHRDL1",
        "full_name":  "CHRDL1 / Chordin-like 1",
        "color":      "#2196A6",
        "narrative":  "BMP antagonist; embryonic expression; immune-cold; zero clinical pipeline",
        "n_cancers":  18,
    },
    "DLK1": {
        "ensembl":    "ENSG00000185559",
        "depmap_sym": "DLK1",
        "full_name":  "DLK1 / Delta-like 1 homolog",
        "color":      "#7C4D99",
        "narrative":  "Fetal imprinting gene; neuroendocrine tumors; Notch pathway; zero ADC pipeline",
        "n_cancers":  19,
    },
}

IMMUNE_MARKERS = {
    "CD8A":  "ENSG00000153563",
    "CD3D":  "ENSG00000167286",
    "IFNG":  "ENSG00000111537",
    "CD274": "ENSG00000120217",
}

DEPMAP_LINEAGES = {
    "Gastric":    "Esophagus/Stomach",
    "Colorectal": "Bowel",
    "Ovarian":    "Ovary/Fallopian Tube",
    "Lung":       "Lung",
}

DEPMAP_THRESHOLD = -0.2
DATA_DIR = OUTPUT_DIR = Path(".")

def strip_version(eid):
    return str(eid).split(".")[0]

def find_gene_row(df, ensembl_base):
    for g in df.index:
        if ensembl_base in strip_version(str(g)):
            return g
    return None

def fmt_p(p):
    if p < 0.001: return "p<0.001"
    return f"p={p:.3f}"

# ── 加载数据 ──────────────────────────────────────────────────────────────────

print("加载 TCGA-STAD...")
stad = pd.read_csv(DATA_DIR / "TCGA-STAD.star_counts.tsv.gz",
                   sep="\t", index_col=0, compression="gzip")
tumor_cols = [c for c in stad.columns if str(c)[13:15] == "01"]
stad_t = stad[tumor_cols] if len(tumor_cols) >= 50 else stad
print(f"  肿瘤样本: {stad_t.shape[1]}")

print("加载临床数据...")
clin_raw = pd.read_csv(DATA_DIR / "STAD_clinical.tsv", sep="\t")
id_col = clin_raw.columns[0]
for col in clin_raw.columns:
    if any(k in col.lower() for k in ["submitter","barcode","patient"]):
        id_col = col; break
clin_raw["patient_id"] = clin_raw[id_col].apply(lambda x: str(x)[:12])
clin_raw = clin_raw.drop_duplicates("patient_id").set_index("patient_id")
days_col   = next((c for c in clin_raw.columns if "days_to_last" in c.lower()), None)
status_col = next((c for c in clin_raw.columns if "vital" in c.lower()), None)

sample_patients = [str(c)[:12] for c in stad_t.columns]
surv_records = []
for i, pid in enumerate(sample_patients):
    if pid not in clin_raw.index: continue
    row = clin_raw.loc[pid]
    if isinstance(row, pd.DataFrame): row = row.iloc[0]
    t = np.nan
    if days_col:
        try: t = float(row[days_col])
        except: pass
    if np.isnan(t):
        for c2 in clin_raw.columns:
            if "days_to_death" in c2.lower():
                try: t = float(row[c2]); break
                except: pass
    s = 1 if "DECEASED" in str(row[status_col]).upper() else 0
    surv_records.append({"col_idx": i, "days": t, "status": s})

surv_df = pd.DataFrame(surv_records)
surv_df = surv_df[surv_df["days"] > 0].dropna(subset=["days"])
surv_df["months"] = surv_df["days"] / 30.44
col_indices = surv_df["col_idx"].values
os_days     = surv_df["months"].values
os_status   = surv_df["status"].values
print(f"  有效生存样本: {len(surv_df)}, 死亡: {surv_df['status'].sum()}")

immune_expr = {}
for marker, eid in IMMUNE_MARKERS.items():
    row = find_gene_row(stad_t, eid)
    if row:
        immune_expr[marker] = stad_t.loc[row].values.astype(float)

print("加载 DepMap...")
depmap = pd.read_csv(DATA_DIR / "CRISPRGeneEffect.csv", index_col=0)
model  = pd.read_csv(DATA_DIR / "Model.csv", index_col=0)

sym_to_col = {}
for col in depmap.columns:
    sym = col.split(" (")[0]
    sym_to_col[sym] = col

lineage_cells = {}
for label, oncotree in DEPMAP_LINEAGES.items():
    cells = model[model["OncotreeLineage"] == oncotree].index
    valid = [c for c in cells if c in depmap.index]
    if len(valid) >= 3:
        lineage_cells[label] = valid
        print(f"  {label}: {len(valid)} 细胞系")

# ── KM ────────────────────────────────────────────────────────────────────────

def km_split(expr_surv, days, status):
    median = np.median(expr_surv)
    high = expr_surv >= median
    low  = ~high

    def km_curve(d, e):
        if len(d) == 0: return np.array([0.0]), np.array([1.0])
        order = np.argsort(d); d, e = d[order], e[order]
        km, t = [1.0], [0.0]
        for i in range(len(d)):
            km.append(km[-1]*(1-e[i]/(len(d)-i)) if e[i] else km[-1])
            t.append(d[i])
        return np.array(t), np.array(km)

    t_h, km_h = km_curve(days[high], status[high])
    t_l, km_l = km_curve(days[low],  status[low])

    O1=E1=O2=E2=0.0
    for t in np.unique(days[status==1]):
        n1=(days[high]>=t).sum(); n2=(days[low]>=t).sum()
        o1=((days[high]==t)&(status[high]==1)).sum()
        o2=((days[low]==t)&(status[low]==1)).sum()
        n=n1+n2
        if n<2: continue
        E1+=n1/n*(o1+o2); O1+=o1
        E2+=n2/n*(o1+o2); O2+=o2

    p=1.0
    if E1>0 and E2>0:
        p=float(1-stats.chi2.cdf((O1-E1)**2/E1+(O2-E2)**2/E2, df=1))
    return t_h, km_h, t_l, km_l, p, int(high.sum()), int(low.sum())

# ── 主循环 ────────────────────────────────────────────────────────────────────

for name, info in CANDIDATES.items():
    print(f"\n{'='*50}\n验证: {info['full_name']}")
    print(f"  发育背景: {info['narrative']}")

    gene_row = find_gene_row(stad_t, info["ensembl"])
    if gene_row is None:
        print(f"  未找到 {info['ensembl']}，跳过"); continue

    gene_expr_all  = stad_t.loc[gene_row].values.astype(float)
    gene_expr_surv = gene_expr_all[col_indices]

    # 基本统计
    nonzero_pct = (gene_expr_all > 0).mean() * 100
    print(f"  非零表达样本: {nonzero_pct:.1f}%")

    corrs = {}
    for marker, expr in immune_expr.items():
        mask = (gene_expr_all > 0) & (expr > 0)
        if mask.sum() >= 20:
            r, p = stats.pearsonr(gene_expr_all[mask], expr[mask])
            corrs[marker] = (round(r,3), float(p))
        else:
            corrs[marker] = (np.nan, 1.0)

    depmap_data = {}
    dep_col = sym_to_col.get(info["depmap_sym"])
    print(f"  DepMap列: {dep_col}")
    if dep_col:
        for label, cells in lineage_cells.items():
            sc = depmap.loc[cells, dep_col].dropna().values
            if len(sc) >= 3:
                depmap_data[label] = sc
                print(f"  {label}: n={len(sc)}, mean={sc.mean():.3f}, "
                      f"pct<{DEPMAP_THRESHOLD}={( sc<DEPMAP_THRESHOLD).mean()*100:.0f}%")

    t_h, km_h, t_l, km_l, logrank_p, n_h, n_l = km_split(
        gene_expr_surv, os_days, os_status)
    print(f"  KM p={logrank_p:.4f}  high={n_h} low={n_l}")
    print(f"  Immune: {', '.join([f'{m}={corrs[m][0]:.3f}' for m in corrs])}")

    cd274_r = corrs.get("CD274",(0,))[0] or 0
    cd8a_r  = corrs.get("CD8A", (0,))[0] or 0
    if cd274_r < -0.1 and cd8a_r < -0.1:
        itype, icolor = "COLD", "#2A9D8F"
    elif cd274_r > 0.15 and cd8a_r > 0.15:
        itype, icolor = "HOT",  "#E05A3A"
    else:
        itype, icolor = "MIXED", "#888888"

    col = info["color"]
    fig = plt.figure(figsize=(13, 10))
    fig.patch.set_facecolor("white")
    gs  = gridspec.GridSpec(2, 2, hspace=0.42, wspace=0.35,
                            left=0.10, right=0.95, top=0.88, bottom=0.10)
    fig.suptitle(f"{info['full_name']} — Four-dimensional validation (TCGA-STAD)",
                 fontsize=14, fontweight="bold", y=0.95)
    fig.text(0.5, 0.91, info["narrative"],
             ha="center", fontsize=9.5, color="#555555", style="italic")

    # A: KM
    ax1 = fig.add_subplot(gs[0,0])
    ax1.step(t_h, km_h, where="post", color=col, lw=2, label=f"High (n={n_h})")
    ax1.step(t_l, km_l, where="post", color="#888888", lw=2, ls="--",
             label=f"Low (n={n_l})")
    ax1.set_xlabel("Time (months)", fontsize=10)
    ax1.set_ylabel("Overall survival", fontsize=10)
    ax1.set_title("A  Survival analysis", fontsize=11, fontweight="bold", loc="left")
    ax1.set_ylim(-0.05, 1.05); ax1.set_xlim(left=0)
    ax1.legend(fontsize=9, framealpha=0.7)
    ax1.text(0.97, 0.97, fmt_p(logrank_p),
             transform=ax1.transAxes, ha="right", va="top", fontsize=11,
             fontweight="bold", color=col if logrank_p < 0.05 else "#555555")
    ax1.spines[["top","right"]].set_visible(False)

    # B: 免疫
    ax2 = fig.add_subplot(gs[0,1])
    markers = list(corrs.keys())
    r_vals  = [corrs[m][0] for m in markers]
    p_vals  = [corrs[m][1] for m in markers]
    bcolors = ["#E05A3A" if (p<0.05 and r<0) else
               (col if (p<0.05 and r>0) else "#CCCCCC")
               for r,p in zip(r_vals, p_vals)]
    ax2.barh(markers, r_vals, color=bcolors, height=0.55, edgecolor="white")
    for i,(r,p) in enumerate(zip(r_vals,p_vals)):
        sig = "***" if p<0.001 else ("**" if p<0.01 else ("*" if p<0.05 else "ns"))
        ax2.text(r-(0.003 if r<0 else -0.003), i, sig,
                 va="center", ha="right" if r<0 else "left", fontsize=9)
    ax2.axvline(0, color="black", lw=0.8)
    ax2.set_xlabel("Pearson r", fontsize=10)
    ax2.set_title("B  Immune microenvironment", fontsize=11, fontweight="bold", loc="left")
    ax2.text(0.97, 0.05, f"Immune: {itype}",
             transform=ax2.transAxes, ha="right", va="bottom",
             fontsize=10, fontweight="bold", color=icolor)
    ax2.spines[["top","right"]].set_visible(False)

    # C: DepMap
    ax3 = fig.add_subplot(gs[1,0])
    if depmap_data:
        lins = list(depmap_data.keys())
        bp = ax3.boxplot([depmap_data[l] for l in lins], patch_artist=True,
                         medianprops=dict(color="white", lw=2),
                         whiskerprops=dict(color="#666666"),
                         capprops=dict(color="#666666"),
                         flierprops=dict(marker="o", ms=3, color="#999999", alpha=0.5))
        for patch in bp["boxes"]:
            patch.set_facecolor(col); patch.set_alpha(0.8)
        ax3.axhline(DEPMAP_THRESHOLD, color="red", ls="--", lw=1.2,
                    label=f"Threshold ({DEPMAP_THRESHOLD})")
        ax3.axhline(0, color="black", lw=0.5, alpha=0.5)
        ax3.set_xticks(range(1, len(lins)+1))
        ax3.set_xticklabels(lins, fontsize=9)
        ax3.legend(fontsize=8, framealpha=0.7)
        ymin = ax3.get_ylim()[0]
        for i, lin in enumerate(lins):
            sc = depmap_data[lin]
            ax3.text(i+1, ymin,
                     f"{sc.mean():.2f}\n({(sc<DEPMAP_THRESHOLD).mean()*100:.0f}%<{DEPMAP_THRESHOLD})",
                     ha="center", fontsize=7, color="#555555")
    else:
        ax3.text(0.5, 0.5, "No DepMap data available",
                 transform=ax3.transAxes, ha="center", va="center",
                 fontsize=11, color="#999999")
    ax3.set_ylabel("Chronos score", fontsize=10)
    ax3.set_title("C  DepMap dependency", fontsize=11, fontweight="bold", loc="left")
    ax3.spines[["top","right"]].set_visible(False)

    # D: 汇总
    ax4 = fig.add_subplot(gs[1,1])
    ax4.axis("off")
    lines = [
        (info["full_name"],            12, "bold",   "normal", col),
        ("",0,"","",""),
        (f"Pan-cancer recurrence: {info['n_cancers']} cancer types",
                                       10, "bold",   "normal", "#222"),
        ("  GO annotation: developmental / morphogenesis",
                                        9, "normal", "normal", "#444"),
        ("",0,"","",""),
        ("Survival (TCGA-STAD)",        10, "bold",   "normal", "#222"),
        (f"  Log-rank {fmt_p(logrank_p)}",
                                         9, "normal", "normal",
                                         col if logrank_p < 0.05 else "#555"),
        ("",0,"","",""),
        ("Immune microenvironment",     10, "bold",   "normal", "#222"),
        (f"  CD8A  r = {corrs.get('CD8A',(np.nan,))[0]:.3f}",
                                         9, "normal", "normal", "#444"),
        (f"  CD274 r = {corrs.get('CD274',(np.nan,))[0]:.3f}",
                                         9, "normal", "normal", "#444"),
        (f"  Classification: {itype}",   9, "bold",   "normal", icolor),
        ("",0,"","",""),
        ("DepMap dependency",           10, "bold",   "normal", "#222"),
    ]
    if depmap_data:
        for lin, sc in depmap_data.items():
            lines.append((
                f"  {lin}: mean={sc.mean():.3f} "
                f"({(sc<DEPMAP_THRESHOLD).mean()*100:.0f}%<{DEPMAP_THRESHOLD})",
                9, "normal", "normal", "#444"))
    else:
        lines.append(("  Not matched in DepMap", 9, "normal", "normal", "#999"))
    lines += [
        ("",0,"","",""),
        ("Clinical pipeline",           10, "bold",   "normal", "#222"),
        (f"  {info['narrative'].split(';')[-1].strip()}",
                                         9, "normal", "italic", "#CC4444"),
    ]

    y = 0.98
    for text, size, weight, style, color_ in lines:
        if text == "": y -= 0.025; continue
        ax4.text(0.03, y, text, transform=ax4.transAxes,
                 fontsize=size, fontweight=weight, fontstyle=style,
                 color=color_, va="top")
        y -= 0.068

    ax4.set_title("D  Validation summary", fontsize=11, fontweight="bold", loc="left")

    out = OUTPUT_DIR / f"TANK_{name}_validation.png"
    plt.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  保存: {out}")

print("\n完成。两张图发给Claude审核。")
