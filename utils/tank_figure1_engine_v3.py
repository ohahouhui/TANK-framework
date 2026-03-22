"""
TANK Paper 3 — Figure 1 v3
修复: Panel C列间距 + Panel B标注重叠
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from scipy import stats
from pathlib import Path

DATA_DIR   = Path(".")
OUTPUT_DIR = Path(".")

COL_TEAL   = "#2A9D8F"
COL_PURPLE = "#7B5EA7"
COL_CORAL  = "#E05A3A"
COL_GRAY   = "#AAAAAA"
COL_DARK   = "#333333"

CANDIDATES = {
    "ENSG00000241186": ("CRIPTO",  COL_CORAL,  "Pipeline gap"),
    "ENSG00000178934": ("LGALS7B", COL_PURPLE, "Mechanism gap"),
    "ENSG00000157765": ("SLC34A2", COL_TEAL,   "Convergence"),
}
ANCHORS = {
    "ENSG00000184697": ("CLDN6",    "#888888"),
    "ENSG00000185686": ("PRAME",    "#888888"),
    "ENSG00000066405": ("CLDN18.2", "#999999"),
}

def strip_version(eid):
    return str(eid).split(".")[0]

def find_gene_row(df, ensembl_base):
    for g in df.index:
        if ensembl_base in strip_version(str(g)):
            return g
    return None

# ── 加载数据 ──────────────────────────────────────────────────────────────────
print("加载数据...")
hits     = pd.read_csv(DATA_DIR / "TANK_pan33_pancancer_hits.csv")
hits_dict = dict(zip(hits["gene_id_base"], hits["n_cancers_top1pct"]))
ann      = pd.read_csv(DATA_DIR / "TANK_candidates_annotated.csv")

stad = pd.read_csv(DATA_DIR / "TCGA-STAD.star_counts.tsv.gz",
                   sep="\t", index_col=0, compression="gzip")
tumor_cols = [c for c in stad.columns if str(c)[13:15] == "01"]
stad_t = stad[tumor_cols] if len(tumor_cols) >= 50 else stad

cd274_row  = find_gene_row(stad_t, "ENSG00000120217")
cd274_expr = stad_t.loc[cd274_row].values.astype(float) if cd274_row else None

def get_r(eid):
    row = find_gene_row(stad_t, eid)
    if row is None or cd274_expr is None: return np.nan
    expr = stad_t.loc[row].values.astype(float)
    mask = (expr > 0) & (cd274_expr > 0)
    if mask.sum() < 20: return np.nan
    r, _ = stats.pearsonr(expr[mask], cd274_expr[mask])
    return round(r, 3)

immune_r = {eid: get_r(eid) for eid in list(CANDIDATES)+list(ANCHORS)}
print("r values:", {k.split("0000")[1][:4]: v for k,v in immune_r.items()})

# ── 画图 ──────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(19, 5.8))
fig.patch.set_facecolor("white")

# Panel C需要更多水平空间
gs = gridspec.GridSpec(1, 3, figure=fig,
                       left=0.06, right=0.98, top=0.88, bottom=0.14,
                       wspace=0.38,
                       width_ratios=[1, 1.15, 1.3])  # C panel更宽

# ══════════════════════════════════════════════════════════════════════════════
# Panel A
# ══════════════════════════════════════════════════════════════════════════════
ax1 = fig.add_subplot(gs[0, 0])

steps = [
    ("All genes\n(TCGA pan-33)",    60656, "#D5E8D4"),
    ("Top 1% variance\n(≥1 cancer)", 2252, "#AED6AE"),
    ("After noise\nfiltering",       2113, "#82C382"),
    ("DepMap\ndependency",             85, "#57AD57"),
    ("Immune-cold\n(COLD)",            17, "#2E8B2E"),
    ("Druggability\ntriage",            3, "#1A5C1A"),
]
y_pos = list(range(len(steps)))[::-1]

for i, (label, n, color) in enumerate(steps):
    y = y_pos[i]
    w = 0.12 + 0.82 * (np.log10(max(n,1)) / np.log10(60656))
    xs = (1 - w) / 2
    ax1.barh(y, w, left=xs, height=0.55, color=color,
             edgecolor="white", linewidth=0.8)
    tc = "white" if n < 300 else "#1A3A1A"
    ax1.text(0.5, y, f"n = {n:,}", ha="center", va="center",
             fontsize=9, fontweight="bold", color=tc)
    ax1.text(-0.02, y, label, ha="right", va="center",
             fontsize=8.5, color=COL_DARK)
    if i < len(steps)-1:
        ax1.annotate("", xy=(0.5, y_pos[i]-0.35), xytext=(0.5, y_pos[i]-0.15),
                     arrowprops=dict(arrowstyle="->", color="#555", lw=1.2))

ax1.set_xlim(-0.55, 1.05)
ax1.set_ylim(-0.7, len(steps)-0.3)
ax1.axis("off")
ax1.set_title("A   Discovery funnel", fontsize=12,
              fontweight="bold", loc="left", pad=8)

# ══════════════════════════════════════════════════════════════════════════════
# Panel B
# ══════════════════════════════════════════════════════════════════════════════
ax2 = fig.add_subplot(gs[0, 1])

bg_n   = ann["n_cancers_top1pct"].values
bg_imm = ann["r_CD274"].values if "r_CD274" in ann.columns else np.full(len(ann), np.nan)
bg_dep = np.array([str(d)=="True" for d in ann["has_depmap_dependency"].values])
valid  = np.isfinite(bg_imm)

ax2.scatter(bg_n[~bg_dep & valid], bg_imm[~bg_dep & valid],
            c=COL_GRAY, s=8, alpha=0.25, linewidths=0, zorder=1)
ax2.scatter(bg_n[bg_dep & valid],  bg_imm[bg_dep & valid],
            c="#5B9BD5", s=12, alpha=0.45, linewidths=0, zorder=2)

# 手动调整每个标注的偏移，避免重叠
label_offsets = {
    "ENSG00000241186": (0.5,  -0.055, "CRIPTO"),    # CRIPTO — 下方
    "ENSG00000178934": (0.5,   0.040, "LGALS7B"),   # LGALS7B — 上方
    "ENSG00000157765": (0.7,   0.035, "SLC34A2"),   # SLC34A2 — 右上
    "ENSG00000184697": (-3.0,  0.015, "CLDN6"),     # 左侧
    "ENSG00000185686": (0.5,   0.030, "PRAME"),
    "ENSG00000066405": (0.5,   0.015, "CLDN18.2"),
}

for eid, (name, color, _) in CANDIDATES.items():
    n  = hits_dict.get(eid, np.nan)
    ir = immune_r.get(eid, np.nan)
    if np.isnan(n) or np.isnan(ir): continue
    ax2.scatter(n, ir, c=color, s=130, zorder=5,
                edgecolors="white", linewidths=1.2)
    dx, dy, lbl = label_offsets.get(eid, (0.5, 0.02, name))
    ax2.annotate(lbl, (n, ir), (n+dx, ir+dy),
                 fontsize=9, fontweight="bold", color=color,
                 arrowprops=dict(arrowstyle="-", color=color, lw=0.8, alpha=0.7))

for eid, (name, color) in ANCHORS.items():
    n  = hits_dict.get(eid, np.nan)
    ir = immune_r.get(eid, np.nan)
    if np.isnan(n) or np.isnan(ir): continue
    ax2.scatter(n, ir, c=color, s=70, zorder=4, marker="D",
                edgecolors="white", linewidths=0.8, alpha=0.8)
    dx, dy, lbl = label_offsets.get(eid, (0.5, 0.015, name))
    ax2.annotate(lbl, (n, ir), (n+dx, ir+dy),
                 fontsize=8, color=color, style="italic",
                 arrowprops=dict(arrowstyle="-", color=color, lw=0.6, alpha=0.5))

ax2.axhline(-0.1, color="#CC4444", lw=0.8, ls="--", alpha=0.6)
xlim = ax2.get_xlim()
ax2.text(xlim[1]*0.96, -0.088, "COLD threshold",
         fontsize=7.5, color="#CC4444", ha="right")

ax2.set_xlabel("Pan-cancer top 1% recurrence (n cancer types)", fontsize=10)
ax2.set_ylabel("CD274 correlation in TCGA-STAD (Pearson r)", fontsize=10)
ax2.set_title("B   Pan-cancer variance landscape", fontsize=12,
              fontweight="bold", loc="left", pad=8)
ax2.spines[["top","right"]].set_visible(False)

leg = [
    Line2D([0],[0], marker='o', color='w', markerfacecolor=COL_GRAY,
           markersize=7, label='No DepMap dep.', alpha=0.6),
    Line2D([0],[0], marker='o', color='w', markerfacecolor='#5B9BD5',
           markersize=7, label='DepMap dep.', alpha=0.8),
    Line2D([0],[0], marker='o', color='w', markerfacecolor=COL_CORAL,
           markersize=9, label='Characterized candidates',
           markeredgecolor='white'),
    Line2D([0],[0], marker='D', color='w', markerfacecolor='#888888',
           markersize=7, label='Validation anchors', alpha=0.8),
]
ax2.legend(handles=leg, fontsize=7.5, loc="lower left",
           framealpha=0.85, edgecolor="#CCCCCC")

# ══════════════════════════════════════════════════════════════════════════════
# Panel C — 宽列，文字不重叠
# ══════════════════════════════════════════════════════════════════════════════
ax3 = fig.add_subplot(gs[0, 2])
ax3.set_xlim(0, 1)
ax3.set_ylim(0, 1)
ax3.axis("off")

# 列x坐标（重新分配，给每列足够空间）
# Candidate | Archetype | Recurrence | Immune | DepMap | Pipeline
cx = [0.00, 0.28, 0.44, 0.56, 0.66, 0.76]
ch = ["Candidate", "Archetype", "Recur-\nrence", "Immune", "Dep-\nMap", "Clinical pipeline"]

for lbl, x in zip(ch, cx):
    ax3.text(x, 0.96, lbl, fontsize=8, fontweight="bold",
             color="#333333", va="top", ha="left", linespacing=1.2)

ax3.add_line(Line2D([0, 1], [0.88, 0.88], color="#333333",
                    lw=1.0, transform=ax3.transAxes))

rows_data = [
    ("SLC34A2 /\nNaPi2b",      "Convergence",   COL_TEAL,
     "20\ncancers", "COLD", "—",   "TUB-040 Ph 1/2\n(NCT06303505)", "active"),
    ("LGALS7B /\nGalectin-7",  "Mechanism\ngap", COL_PURPLE,
     "8\ncancers",  "COLD", "Yes", "None\n(PD-1 mech.)",             "gap"),
    ("CRIPTO /\nTDGF1",        "Pipeline\ngap",  COL_CORAL,
     "7\ncancers",  "COLD", "Yes", "None\n(embryonic)",              "gap"),
]

row_ys = [0.70, 0.43, 0.16]

for i, (cand, arch, color, nc, imm, dep, pipe, ptype) in enumerate(rows_data):
    y = row_ys[i]

    # 候选背景
    ax3.add_patch(mpatches.FancyBboxPatch(
        (cx[0]-0.01, y-0.10), 0.26, 0.22,
        boxstyle="round,pad=0.01",
        facecolor=color, alpha=0.12,
        transform=ax3.transAxes, clip_on=False))
    ax3.text(cx[0], y+0.05, cand, fontsize=8.5,
             fontweight="bold", color=color, va="top", linespacing=1.3)

    # Archetype
    arch_bg = {"Convergence": COL_TEAL,
               "Mechanism\ngap": COL_PURPLE,
               "Pipeline\ngap":  COL_CORAL}[arch]
    ax3.add_patch(mpatches.FancyBboxPatch(
        (cx[1]-0.005, y-0.02), 0.14, 0.18,
        boxstyle="round,pad=0.01",
        facecolor=arch_bg, alpha=0.15,
        transform=ax3.transAxes, clip_on=False))
    ax3.text(cx[1], y+0.05, arch, fontsize=8,
             fontweight="bold", color=arch_bg, va="top", linespacing=1.3)

    # 其他列
    vals = [nc, imm, dep, pipe]
    for j, (val, x) in enumerate(zip(vals, cx[2:])):
        pipe_c = COL_TEAL if ptype == "active" else "#CC4444"
        fc = pipe_c if j == 3 else "#333333"
        fw = "bold" if (j == 3 and ptype == "active") else "normal"
        ax3.text(x, y+0.05, val, fontsize=8 if j < 3 else 8,
                 color=fc, fontweight=fw, va="top", linespacing=1.3)

    if i < len(rows_data)-1:
        ax3.add_line(Line2D([0, 1], [y-0.12, y-0.12],
                            color="#DDDDDD", lw=0.8,
                            transform=ax3.transAxes))

ax3.set_title("C   Translational archetype classification",
              fontsize=12, fontweight="bold", loc="left", pad=8)

# ── 保存 ──────────────────────────────────────────────────────────────────────
out = OUTPUT_DIR / "TANK_paper3_Figure1_engine_overview.png"
plt.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
plt.close()
print(f"\n保存: {out}")
