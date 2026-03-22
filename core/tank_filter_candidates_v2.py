"""
TANK Candidate Filter v2 — 修复DepMap列名匹配 + merge bug
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ─── 配置 ────────────────────────────────────────────────────────────────────

DATA_DIR = Path(".")

PAN33_HITS   = DATA_DIR / "TANK_pan33_pancancer_hits.csv"
DEPMAP_FILE  = DATA_DIR / "CRISPRGeneEffect.csv"
DEPMAP_MODEL = DATA_DIR / "Model.csv"
STAD_DATA    = DATA_DIR / "TCGA-STAD.star_counts.tsv.gz"
OUTPUT_FILE  = DATA_DIR / "TANK_candidates_final.csv"

DEPMAP_THRESHOLD    = -0.2
DEPMAP_LINEAGES     = ["Gastric", "Colorectal", "Lung", "Ovarian", "Pancreatic"]

IMMUNE_MARKERS = {
    "CD8A":  "ENSG00000153563",
    "CD3D":  "ENSG00000167286",
    "IFNG":  "ENSG00000111537",
    "CD274": "ENSG00000120217",
}

KNOWN_TARGETS = {
    "CLDN18.2": "ENSG00000066405",
    "CLDN6":    "ENSG00000184697",
    "PRAME":    "ENSG00000185686",
    "MSLN":     "ENSG00000102854",
}

def strip_version(eid):
    return str(eid).split(".")[0]

# ─── Layer 1 ─────────────────────────────────────────────────────────────────

print("=" * 60)
print("TANK 四层漏斗筛选器 v2")
print("=" * 60)

hits = pd.read_csv(PAN33_HITS)
print(f"\n[Layer 1] 泛癌命中基因: {len(hits)}")

# ─── Layer 2 ─────────────────────────────────────────────────────────────────

UBIQUITOUS_BLACKLIST = {
    "ENSG00000111640", "ENSG00000075624",
    "ENSG00000229807", "ENSG00000129824",
}

hits_l2 = hits[~hits["gene_id_base"].isin(UBIQUITOUS_BLACKLIST)].copy()
print(f"[Layer 2] 黑名单过滤: {len(hits)} → {len(hits_l2)}")

# ─── Layer 3: DepMap ─────────────────────────────────────────────────────────

print(f"\n[Layer 3] DepMap依赖性...")

depmap_rows = []

if DEPMAP_FILE.exists() and DEPMAP_MODEL.exists():
    print("  加载DepMap（约1-2分钟）...")
    depmap = pd.read_csv(DEPMAP_FILE, index_col=0)
    model  = pd.read_csv(DEPMAP_MODEL, index_col=0)

    # 诊断：打印前5个列名，看格式
    print(f"  DepMap列名样例: {list(depmap.columns[:5])}")
    print(f"  DepMap行数(细胞系): {len(depmap)}, 列数(基因): {len(depmap.columns)}")

    # 构建 Ensembl base ID → DepMap列名 的映射
    # DepMap格式通常是 "TP53 (7157)" 或 "TP53 (ENSG00000141510)"
    # 需要判断括号里是Entrez ID还是Ensembl ID
    col_sample = depmap.columns[0]
    print(f"  列名格式示例: '{col_sample}'")

    # 尝试两种格式
    ensembl_map = {}  # ensembl_base → col_name
    
    for col in depmap.columns:
        # 提取括号内容
        if "(" in col and ")" in col:
            bracket = col.split("(")[-1].rstrip(")")
            if bracket.startswith("ENSG"):
                # 格式: GENENAME (ENSGXXXXXXX)
                eid_base = strip_version(bracket)
                ensembl_map[eid_base] = col
            # else: 括号里是Entrez ID，跳过（用基因名匹配会更复杂）

    print(f"  Ensembl直接匹配列数: {len(ensembl_map)}")

    if len(ensembl_map) == 0:
        # DepMap用Entrez ID格式，需要换策略：用基因symbol匹配
        # 这里退化为：标记为unknown，后续手动处理
        print("  [注意] DepMap列名使用Entrez ID格式，非Ensembl格式")
        print("  策略：用候选基因中已知symbol做抽样验证")
        
        # 用已知靶点测试
        test_genes = {"CLDN6": "CLDN6", "PRAME": "PRAME", "MSLN": "MSLN", "CLDN18": "CLDN18"}
        for sym, sym2 in test_genes.items():
            matches = [c for c in depmap.columns if c.startswith(sym + " ") or c.startswith(sym2 + " ")]
            if matches:
                print(f"  找到 {sym}: {matches[0]}")
        
        # 为所有候选标记unknown
        for eid in hits_l2["gene_id_base"]:
            depmap_rows.append({"gene_id_base": eid, "has_depmap_dependency": "unknown"})
    else:
        # Ensembl格式，正常匹配
        for _, row in hits_l2.iterrows():
            eid = row["gene_id_base"]
            entry = {"gene_id_base": eid, "has_depmap_dependency": False}
            
            col = ensembl_map.get(eid)
            if col is None:
                depmap_rows.append(entry)
                continue

            has_dep = False
            for lineage in DEPMAP_LINEAGES:
                lin_cells = model[
                    model["OncotreeLineage"].str.contains(lineage, case=False, na=False)
                ].index
                valid = [c for c in lin_cells if c in depmap.index]
                if len(valid) < 3:
                    continue
                scores = depmap.loc[valid, col].dropna()
                if len(scores) >= 3:
                    m = scores.mean()
                    pct = (scores < DEPMAP_THRESHOLD).mean() * 100
                    entry[f"depmap_{lineage}_mean"] = round(m, 3)
                    entry[f"depmap_{lineage}_pct"] = round(pct, 1)
                    if m < DEPMAP_THRESHOLD:
                        has_dep = True

            entry["has_depmap_dependency"] = has_dep
            depmap_rows.append(entry)

        n_dep = sum(1 for r in depmap_rows if r.get("has_depmap_dependency") is True)
        print(f"  有功能依赖的基因: {n_dep}/{len(hits_l2)}")

else:
    print("  [跳过] DepMap文件不存在")
    for eid in hits_l2["gene_id_base"]:
        depmap_rows.append({"gene_id_base": eid, "has_depmap_dependency": "not_checked"})

depmap_df = pd.DataFrame(depmap_rows)

# ─── Layer 4: 免疫分型 ───────────────────────────────────────────────────────

print(f"\n[Layer 4] 免疫微环境分型...")

immune_rows = []

if STAD_DATA.exists():
    print("  加载TCGA-STAD...")
    stad = pd.read_csv(STAD_DATA, sep="\t", index_col=0, compression="gzip")

    # 肿瘤样本
    tumor_cols = [c for c in stad.columns if str(c)[13:15] == "01"] if any(len(str(c)) > 13 for c in stad.columns) else stad.columns
    stad_t = stad[tumor_cols] if len(tumor_cols) >= 50 else stad

    # 免疫标记物
    immune_expr = {}
    for marker, eid in IMMUNE_MARKERS.items():
        matches = [g for g in stad_t.index if eid in strip_version(str(g))]
        if matches:
            immune_expr[marker] = stad_t.loc[matches[0]].values.astype(float)

    if immune_expr:
        for eid in hits_l2["gene_id_base"]:
            matches = [g for g in stad_t.index if eid in strip_version(str(g))]
            if not matches:
                continue

            gene_expr = stad_t.loc[matches[0]].values.astype(float)
            corrs = {}
            for marker, expr in immune_expr.items():
                # 只取非零样本
                mask = (gene_expr > 0) & (expr > 0)
                if mask.sum() < 20:
                    corrs[f"r_{marker}"] = np.nan
                else:
                    corrs[f"r_{marker}"] = round(np.corrcoef(gene_expr[mask], expr[mask])[0, 1], 3)

            cd274_r = corrs.get("r_CD274", 0) or 0
            cd8a_r  = corrs.get("r_CD8A", 0) or 0

            if cd274_r < -0.1 and cd8a_r < -0.1:
                itype = "COLD"
            elif cd274_r > 0.2 and cd8a_r > 0.2:
                itype = "HOT"
            else:
                itype = "MIXED"

            immune_rows.append({"gene_id_base": eid, "immune_type": itype, **corrs})

        print(f"  完成: {len(immune_rows)} 个基因")
        cold = sum(1 for r in immune_rows if r["immune_type"] == "COLD")
        hot  = sum(1 for r in immune_rows if r["immune_type"] == "HOT")
        print(f"  COLD: {cold}, HOT: {hot}, MIXED: {len(immune_rows)-cold-hot}")
    else:
        print("  [警告] 未找到免疫标记物")
else:
    print("  [跳过] TCGA-STAD不存在")

immune_df = pd.DataFrame(immune_rows) if immune_rows else pd.DataFrame({"gene_id_base": hits_l2["gene_id_base"]})

# ─── 合并 ────────────────────────────────────────────────────────────────────

print("\n合并结果...")

final = hits_l2[["gene_id_base", "n_cancers_top1pct"]].copy()
final = final.merge(depmap_df, on="gene_id_base", how="left")
if "gene_id_base" in immune_df.columns:
    final = final.merge(immune_df, on="gene_id_base", how="left")

# priority score（标量列，避免DataFrame列冲突）
dep_col = final["has_depmap_dependency"]
final["depmap_flag"] = dep_col.apply(lambda x: 1 if x is True or x == True else 0)

if "immune_type" in final.columns:
    final["cold_flag"] = (final["immune_type"] == "COLD").astype(int)
else:
    final["cold_flag"] = 0

final["priority_score"] = (
    final["n_cancers_top1pct"] * 3 +
    final["depmap_flag"] * 5 +
    final["cold_flag"] * 2
)

final = final.sort_values("priority_score", ascending=False).reset_index(drop=True)
final.to_csv(OUTPUT_FILE, index=False)
print(f"已保存: {OUTPUT_FILE}  ({len(final)} 个候选基因)")

# ─── 已知靶点验证 ─────────────────────────────────────────────────────────────

print("\n=== 已知靶点验证 ===")
for name, eid in KNOWN_TARGETS.items():
    row = final[final["gene_id_base"] == eid]
    if len(row) > 0:
        r = row.iloc[0]
        n = r["n_cancers_top1pct"]
        itype = r.get("immune_type", "N/A")
        score = r["priority_score"]
        print(f"  ✅ {name:<12} n_cancers={int(n):<4} immune={itype:<6} score={score:.0f}")
    else:
        print(f"  ❌ {name:<12} 未命中")

# ─── Top 30 ──────────────────────────────────────────────────────────────────

print(f"\n=== Top 30 候选 ===")
show_cols = ["gene_id_base", "n_cancers_top1pct", "has_depmap_dependency", "immune_type", "priority_score"]
show_cols = [c for c in show_cols if c in final.columns]
print(final[show_cols].head(30).to_string(index=False))

print("\n下一步：把 TANK_candidates_final.csv 发给我，我帮你做symbol转换 + ClinicalTrials比对")
