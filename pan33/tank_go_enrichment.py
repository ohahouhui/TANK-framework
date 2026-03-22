"""
TANK GO富集分析
================
问题：TANK高分候选是否富集"发育重激活"相关通路？
输入：TANK_candidates_annotated.csv
输出：
  TANK_GO_enrichment.png  — 富集气泡图
  TANK_GO_results.csv     — 完整富集结果
  TANK_GO_developmental.txt — 发育相关候选列表

用mygene.info获取GO注释，用Fisher精确检验做富集。
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json
import time
import urllib.request
import urllib.parse
from scipy import stats
from pathlib import Path
from collections import defaultdict

DATA_DIR   = Path(".")
OUTPUT_DIR = Path(".")

# ── 配置 ─────────────────────────────────────────────────────────────────────

# 分析两组：top候选 vs 背景
# Top候选：n_cancers_top1pct >= 5（同CLDN6级别以上）
TOP_THRESHOLD = 5

# 感兴趣的GO term关键词（"大鱼假说"：发育重激活）
DEVELOPMENTAL_KEYWORDS = [
    "embryo", "embryonic", "fetal", "developmental", "morphogenesis",
    "differentiation", "stem cell", "gastrulation", "organogenesis",
    "cell fate", "pattern formation", "germ layer", "endoderm", "mesoderm",
    "proliferation", "cell cycle",  # 肿瘤增殖
    "immune evasion", "immune suppression",  # 免疫逃逸
]

# ── 加载候选列表 ──────────────────────────────────────────────────────────────

print("加载候选列表...")
ann = pd.read_csv(DATA_DIR / "TANK_candidates_annotated.csv")
print(f"  总候选: {len(ann)}")

# 有symbol的基因
ann_valid = ann[ann["symbol"].notna()].copy()
print(f"  有symbol: {len(ann_valid)}")

top_genes = ann_valid[ann_valid["n_cancers_top1pct"] >= TOP_THRESHOLD]
bg_genes  = ann_valid[ann_valid["n_cancers_top1pct"] < TOP_THRESHOLD]
print(f"  Top候选 (n_cancers>={TOP_THRESHOLD}): {len(top_genes)}")
print(f"  背景基因 (n_cancers<{TOP_THRESHOLD}): {len(bg_genes)}")

# ── 批量获取GO注释 ────────────────────────────────────────────────────────────

print("\n获取GO注释（mygene.info）...")

def fetch_go_batch(ensembl_ids):
    """批量获取GO biological process注释"""
    url = "https://mygene.info/v3/gene"
    payload = urllib.parse.urlencode({
        "ids":     ",".join(ensembl_ids),
        "fields":  "go.BP,symbol,name",
        "species": "human",
        "scopes":  "ensembl.gene",
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, method="POST",
        headers={"Content-Type": "application/x-www-form-urlencoded",
                 "User-Agent": "TANK-research/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode())
    except Exception as e:
        print(f"  [错误] {e}")
        return []

all_eids = ann_valid["gene_id_base"].tolist()
go_map   = {}  # ensembl → list of GO terms (id, term)

BATCH = 200
total_batches = (len(all_eids) + BATCH - 1) // BATCH

for i in range(0, len(all_eids), BATCH):
    batch = all_eids[i:i+BATCH]
    bn    = i // BATCH + 1
    print(f"  批次 {bn}/{total_batches}...", end=" ", flush=True)
    data  = fetch_go_batch(batch)
    count = 0
    for item in data:
        if not isinstance(item, dict) or item.get("notfound"):
            continue
        eid = item.get("query", "")
        go_bp = item.get("go", {}).get("BP", [])
        if isinstance(go_bp, dict):
            go_bp = [go_bp]
        terms = [(g.get("id",""), g.get("term","")) for g in go_bp if isinstance(g, dict)]
        if terms:
            go_map[eid] = terms
            count += 1
    print(f"OK ({count} 有GO注释)")
    time.sleep(0.3)

# ── 统计GO term频率 ───────────────────────────────────────────────────────────

print("\n计算GO term频率...")

def count_go_terms(gene_list, go_map):
    """统计基因列表中每个GO term出现次数"""
    counter = defaultdict(set)  # term_id → set of genes
    term_names = {}
    for _, row in gene_list.iterrows():
        eid = row["gene_id_base"]
        if eid not in go_map:
            continue
        for go_id, go_term in go_map[eid]:
            counter[go_id].add(eid)
            term_names[go_id] = go_term
    return counter, term_names

top_counts, term_names = count_go_terms(top_genes, go_map)
bg_counts, _           = count_go_terms(bg_genes,  go_map)

print(f"  Top基因覆盖GO term数: {len(top_counts)}")
print(f"  背景基因覆盖GO term数: {len(bg_counts)}")

# ── Fisher精确检验 ────────────────────────────────────────────────────────────

print("\n运行Fisher精确检验...")

n_top = len(top_genes)
n_bg  = len(bg_genes)
n_total = n_top + n_bg

results = []
all_go_ids = set(top_counts.keys()) | set(bg_counts.keys())

for go_id in all_go_ids:
    a = len(top_counts.get(go_id, set()))   # top中有该GO term
    b = len(bg_counts.get(go_id, set()))    # bg中有该GO term
    c = n_top - a                            # top中无该GO term
    d = n_bg  - b                            # bg中无该GO term

    if a < 3:   # 至少3个top基因才有意义
        continue

    _, p = stats.fisher_exact([[a, b], [c, d]], alternative="greater")

    # fold enrichment
    rate_top = a / n_top
    rate_bg  = (b / n_bg) if b > 0 else 0.001
    fe       = rate_top / rate_bg

    results.append({
        "go_id":       go_id,
        "go_term":     term_names.get(go_id, ""),
        "n_top":       a,
        "n_bg":        b,
        "pct_top":     round(rate_top * 100, 1),
        "pct_bg":      round(rate_bg  * 100, 1),
        "fold_enrich": round(fe, 2),
        "p_value":     p,
    })

df_res = pd.DataFrame(results)
if len(df_res) == 0:
    print("  [警告] 没有符合条件的GO term，请检查网络连接和GO注释获取")
else:
    # Bonferroni校正
    df_res["p_adj"] = np.minimum(df_res["p_value"] * len(df_res), 1.0)
    df_res = df_res.sort_values("p_value").reset_index(drop=True)

    sig = df_res[df_res["p_adj"] < 0.05]
    print(f"  显著富集GO term (Bonferroni p_adj<0.05): {len(sig)}")
    print(f"\n  Top 20 富集term:")
    print(df_res[["go_term","n_top","fold_enrich","p_value","p_adj"]].head(20).to_string(index=False))

    df_res.to_csv(OUTPUT_DIR / "TANK_GO_results.csv", index=False)
    print(f"\n  保存: TANK_GO_results.csv")

# ── 发育相关候选筛选 ──────────────────────────────────────────────────────────

print("\n筛选发育相关候选...")

dev_candidates = []
for _, row in ann_valid.iterrows():
    eid = row["gene_id_base"]
    if eid not in go_map:
        continue
    terms_str = " ".join([t.lower() for _, t in go_map[eid]])
    matched = [kw for kw in DEVELOPMENTAL_KEYWORDS if kw in terms_str]
    if matched:
        dev_candidates.append({
            "symbol":          row.get("symbol", ""),
            "gene_id_base":    eid,
            "n_cancers":       row["n_cancers_top1pct"],
            "immune_type":     row.get("immune_type", ""),
            "depmap_dep":      row.get("has_depmap_dependency", ""),
            "matched_keywords": ", ".join(matched[:5]),
        })

dev_df = pd.DataFrame(dev_candidates)
if len(dev_df) > 0:
    dev_df = dev_df.sort_values("n_cancers", ascending=False)
    print(f"  发育相关候选: {len(dev_df)}")
    print(f"\n  Top 30 发育相关 + TANK高分:")
    print(dev_df.head(30).to_string(index=False))
    dev_df.to_csv(OUTPUT_DIR / "TANK_developmental_candidates.csv", index=False)

# ── 可视化：富集气泡图 ────────────────────────────────────────────────────────

if len(df_res) > 0:
    print("\n生成富集气泡图...")

    # 选top25最显著
    plot_df = df_res.head(25).copy()
    plot_df["neg_log10_p"] = -np.log10(plot_df["p_value"].clip(1e-10))

    # 截短长term名
    plot_df["label"] = plot_df["go_term"].apply(
        lambda x: x[:55] + "..." if len(x) > 55 else x)

    # 颜色：是否包含发育关键词
    def is_dev(term):
        return any(kw in term.lower() for kw in DEVELOPMENTAL_KEYWORDS)

    plot_df["is_dev"] = plot_df["go_term"].apply(is_dev)

    fig, ax = plt.subplots(figsize=(10, max(8, len(plot_df) * 0.32)))
    fig.patch.set_facecolor("white")

    colors = ["#E05A3A" if d else "#5B9BD5" for d in plot_df["is_dev"]]
    sizes  = np.clip(plot_df["n_top"] * 15, 30, 400)

    y_pos = range(len(plot_df))[::-1]
    scatter = ax.scatter(plot_df["fold_enrich"], list(y_pos),
                         s=sizes, c=colors, alpha=0.75,
                         edgecolors="white", linewidths=0.8, zorder=3)

    ax.set_yticks(list(range(len(plot_df))))
    ax.set_yticklabels([plot_df["label"].iloc[-(i+1)] for i in range(len(plot_df))],
                       fontsize=9)
    ax.set_xlabel("Fold enrichment (top vs background)", fontsize=11)
    ax.set_title("GO Biological Process enrichment\nTANK top candidates (n_cancers ≥ 5) vs background",
                 fontsize=12, fontweight="bold")
    ax.axvline(1.0, color="#888", lw=0.8, ls="--", alpha=0.5)
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.2)

    # 图例
    from matplotlib.lines import Line2D
    leg = [
        Line2D([0],[0], marker='o', color='w', markerfacecolor='#E05A3A',
               markersize=10, label='Developmental/immune keyword'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor='#5B9BD5',
               markersize=10, label='Other biological process'),
    ]
    ax.legend(handles=leg, fontsize=9, loc="lower right")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "TANK_GO_enrichment.png",
                dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  保存: TANK_GO_enrichment.png")

# ── 最终报告 ──────────────────────────────────────────────────────────────────

print("\n" + "="*60)
print("分析完成")
print("="*60)

if len(df_res) > 0 and len(sig) > 0:
    # 检查发育相关term是否在显著富集里
    dev_sig = sig[sig["go_term"].apply(lambda x: any(
        kw in x.lower() for kw in ["embryo","develop","differ","stem","fetal"]))]

    if len(dev_sig) > 0:
        print(f"\n✅ 大鱼假说初步支持：")
        print(f"   {len(dev_sig)} 个发育相关GO term在Top候选中显著富集")
        print("\n  显著富集的发育term:")
        print(dev_sig[["go_term","n_top","fold_enrich","p_adj"]].head(10).to_string(index=False))
    else:
        print(f"\n⚠️  发育相关GO term未在显著富集列表中")
        print(f"   最显著的term是: {df_res.iloc[0]['go_term']}")
        print(f"   这可能意味着大鱼是另一种模式——看气泡图")

print("\n输出文件:")
print("  TANK_GO_enrichment.png      — 富集气泡图")
print("  TANK_GO_results.csv         — 完整富集结果")
print("  TANK_developmental_candidates.csv — 发育相关候选列表")
