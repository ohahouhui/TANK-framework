"""
TANK Step 2 v3: Symbol转换 + DepMap Entrez匹配
改用 POST 请求避免 URL 过长 400 错误
"""

import pandas as pd
import numpy as np
import json
import time
import urllib.request
import urllib.parse
from pathlib import Path

DATA_DIR     = Path(".")
INPUT_FILE   = DATA_DIR / "TANK_candidates_final.csv"
DEPMAP_FILE  = DATA_DIR / "CRISPRGeneEffect.csv"
DEPMAP_MODEL = DATA_DIR / "Model.csv"
OUTPUT_FILE  = DATA_DIR / "TANK_candidates_annotated.csv"

DEPMAP_THRESHOLD = -0.2
DEPMAP_LINEAGES  = ["Gastric", "Colorectal", "Lung", "Ovarian", "Pancreatic"]

FILTER_SYMBOL_PREFIXES = (
    "IGHV", "IGHD", "IGHJ", "IGHG", "IGHA", "IGHM", "IGHE",
    "IGLV", "IGLJ", "IGLC", "IGKV", "IGKJ", "IGKC",
    "TRAV", "TRAJ", "TRBV", "TRBJ", "TRBD", "TRGV", "TRDV",
)

KNOWN_TARGETS = {
    "CLDN18.2": "ENSG00000066405",
    "CLDN6":    "ENSG00000184697",
    "PRAME":    "ENSG00000185686",
    "MSLN":     "ENSG00000102854",
    "MUC16":    "ENSG00000181143",
}

# ─── 加载 ────────────────────────────────────────────────────────────────────

print("=" * 60)
print("TANK Symbol转换 + DepMap匹配 v3")
print("=" * 60)

df = pd.read_csv(INPUT_FILE)
eids = df["gene_id_base"].tolist()
print(f"输入候选基因: {len(eids)}")

# ─── mygene.info POST 批量查询 ───────────────────────────────────────────────

print("\n[Step 1] Ensembl → Symbol 转换（POST请求）...")

def query_mygene_post(ensembl_ids):
    """用 POST 请求，避免 URL 长度限制"""
    url = "https://mygene.info/v3/gene"
    payload = urllib.parse.urlencode({
        "ids":     ",".join(ensembl_ids),
        "fields":  "symbol,entrezgene,type_of_gene,name",
        "species": "human",
        "scopes":  "ensembl.gene",
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "User-Agent": "TANK-research/1.0",
        }
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode())
    except Exception as e:
        print(f"    [错误] {e}")
        return []

results_map = {}
BATCH = 200
total_batches = (len(eids) + BATCH - 1) // BATCH

for i in range(0, len(eids), BATCH):
    batch = eids[i:i+BATCH]
    bn = i // BATCH + 1
    print(f"  批次 {bn}/{total_batches}...", end=" ", flush=True)
    data = query_mygene_post(batch)
    count = 0
    for item in data:
        if isinstance(item, dict) and "query" in item:
            eid = item["query"]
            if item.get("notfound"):
                results_map[eid] = {"symbol": None, "entrez": None, "type": None, "name": None}
            else:
                entrez_raw = item.get("entrezgene")
                results_map[eid] = {
                    "symbol": item.get("symbol"),
                    "entrez": str(int(entrez_raw)) if entrez_raw is not None else None,
                    "type":   item.get("type_of_gene"),
                    "name":   item.get("name"),
                }
                count += 1
    print(f"OK ({count} 个成功)")
    time.sleep(0.3)

for eid in eids:
    if eid not in results_map:
        results_map[eid] = {"symbol": None, "entrez": None, "type": None, "name": None}

df["symbol"]    = df["gene_id_base"].map(lambda x: results_map[x]["symbol"])
df["entrez"]    = df["gene_id_base"].map(lambda x: results_map[x]["entrez"])
df["gene_type"] = df["gene_id_base"].map(lambda x: results_map[x]["type"])
df["gene_name"] = df["gene_id_base"].map(lambda x: results_map[x]["name"])

found = df["symbol"].notna().sum()
print(f"\n转换成功: {found}/{len(df)}")

# ─── 过滤假信号 ──────────────────────────────────────────────────────────────

print("\n[Step 2] 过滤免疫球蛋白/TCR假信号...")
before = len(df)

def is_false_signal(row):
    sym   = str(row["symbol"] or "")
    gtype = str(row["gene_type"] or "")
    for p in FILTER_SYMBOL_PREFIXES:
        if sym.startswith(p):
            return True
    if "pseudo" in gtype.lower():
        return True
    return False

df_clean = df[~df.apply(is_false_signal, axis=1)].copy()
removed = df[df.apply(is_false_signal, axis=1)]["symbol"].dropna().tolist()
print(f"  {before} → {len(df_clean)}（移除 {before-len(df_clean)} 个假信号）")
if removed:
    print(f"  样例: {', '.join(removed[:15])}")

# ─── DepMap Entrez 匹配 ──────────────────────────────────────────────────────

print("\n[Step 3] DepMap依赖性（Entrez匹配）...")

if DEPMAP_FILE.exists() and DEPMAP_MODEL.exists():
    print("  加载DepMap...")
    depmap = pd.read_csv(DEPMAP_FILE, index_col=0)
    model  = pd.read_csv(DEPMAP_MODEL, index_col=0)

    # Entrez → DepMap列名
    entrez_to_col = {}
    for col in depmap.columns:
        if "(" in col:
            bracket = col.split("(")[-1].rstrip(")")
            if bracket.isdigit():
                entrez_to_col[bracket] = col
    print(f"  Entrez映射: {len(entrez_to_col)} 列")

    # 各谱系细胞系
    lineage_cells = {}
    for lin in DEPMAP_LINEAGES:
        cells = model[model["OncotreeLineage"].str.contains(lin, case=False, na=False)].index
        valid = [c for c in cells if c in depmap.index]
        if len(valid) >= 3:
            lineage_cells[lin] = valid
            print(f"  {lin}: {len(valid)} 细胞系")

    dep_rows = []
    n_matched = 0

    for _, row in df_clean.iterrows():
        entrez = row["entrez"]
        entry  = {"gene_id_base": row["gene_id_base"]}

        if pd.isna(entrez) or str(entrez) not in entrez_to_col:
            entry["has_depmap_dependency"] = "no_match"
            dep_rows.append(entry)
            continue

        col      = entrez_to_col[str(entrez)]
        n_matched += 1
        has_dep  = False

        for lin, cells in lineage_cells.items():
            scores = depmap.loc[cells, col].dropna()
            if len(scores) < 3:
                continue
            m   = scores.mean()
            pct = (scores < DEPMAP_THRESHOLD).mean() * 100
            entry[f"depmap_{lin}_mean"] = round(m, 3)
            entry[f"depmap_{lin}_pct"]  = round(pct, 1)
            if m < DEPMAP_THRESHOLD:
                has_dep = True

        entry["has_depmap_dependency"] = has_dep
        dep_rows.append(entry)

    print(f"  Entrez匹配成功: {n_matched}/{len(df_clean)}")

    dep_df  = pd.DataFrame(dep_rows)
    old_dep = [c for c in df_clean.columns if "depmap" in c or c == "has_depmap_dependency"]
    df_clean = df_clean.drop(columns=old_dep, errors="ignore")
    df_clean = df_clean.merge(dep_df, on="gene_id_base", how="left")

    n_dep = (df_clean["has_depmap_dependency"] == True).sum()
    print(f"  有功能依赖的基因: {n_dep}")

# ─── 优先级重算 ──────────────────────────────────────────────────────────────

df_clean["depmap_flag"] = (df_clean["has_depmap_dependency"] == True).astype(int)
df_clean["cold_flag"]   = (df_clean.get("immune_type", pd.Series([""] * len(df_clean))) == "COLD").astype(int)
df_clean["priority_score"] = (
    df_clean["n_cancers_top1pct"] * 3 +
    df_clean["depmap_flag"] * 5 +
    df_clean["cold_flag"] * 2
)
df_clean = df_clean.sort_values("priority_score", ascending=False).reset_index(drop=True)
df_clean.to_csv(OUTPUT_FILE, index=False)
print(f"\n已保存: {OUTPUT_FILE}  ({len(df_clean)} 个候选)")

# ─── 已知靶点验证 ─────────────────────────────────────────────────────────────

print("\n=== 已知靶点验证 ===")
for name, eid in KNOWN_TARGETS.items():
    row = df_clean[df_clean["gene_id_base"] == eid]
    if len(row) > 0:
        r     = row.iloc[0]
        sym   = r["symbol"] or "?"
        n     = int(r["n_cancers_top1pct"])
        itype = r.get("immune_type", "N/A") or "N/A"
        dep   = r.get("has_depmap_dependency", "?")
        score = r["priority_score"]
        print(f"  ✅ {name:<12} {str(sym):<10} n={n:<4} immune={str(itype):<6} depmap={str(dep):<8} score={score:.0f}")
    else:
        print(f"  ❌ {name} 未命中（已被过滤）")

# ─── Top 40 ──────────────────────────────────────────────────────────────────

print(f"\n=== Top 40 候选靶点 ===")
show = ["symbol", "gene_id_base", "n_cancers_top1pct",
        "has_depmap_dependency", "immune_type", "priority_score"]
show = [c for c in show if c in df_clean.columns]
pd.set_option("display.max_rows", 50)
pd.set_option("display.width", 130)
pd.set_option("display.max_colwidth", 20)
print(df_clean[show].head(40).to_string(index=True))

# ─── 黄金候选池 ──────────────────────────────────────────────────────────────

if "has_depmap_dependency" in df_clean.columns and "immune_type" in df_clean.columns:
    gold = df_clean[
        (df_clean["has_depmap_dependency"] == True) &
        (df_clean["immune_type"] == "COLD")
    ]
    print(f"\n=== 🥇 黄金候选池（DepMap依赖 + 免疫冷）: {len(gold)} 个 ===")
    if len(gold) > 0:
        print(gold[show].to_string(index=True))

print("\n完成。把输出发给Claude做ClinicalTrials比对。")
