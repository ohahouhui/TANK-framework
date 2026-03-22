import pandas as pd
import numpy as np

print("[INFO] 正在加载数据...")
df = pd.read_csv("TCGA-STAD.star_counts.tsv.gz", sep="\t", index_col=0, compression="gzip")
print(f"[OK] {df.shape[0]} 个基因，{df.shape[1]} 个样本")

# 需要过滤的基因ID（性别相关+非编码RNA噪音）
noise_genes = [
    "ENSG00000182333",  # XIST
    "ENSG00000229807",  # XIST-AS
    "ENSG00000129824",  # RPS4Y1
    "ENSG00000012817",  # KDM5D
    "ENSG00000221867",  # MALAT1
    "ENSG00000229859",  # LINC01234
]

# 过滤
def is_noise(gene_id):
    for n in noise_genes:
        if n in gene_id:
            return True
    return False

mask = ~df.index.map(is_noise)
df_clean = df[mask]
print(f"[OK] 过滤后剩余 {df_clean.shape[0]} 个基因")

# 计算方差排序
variance = df_clean.var(axis=1)
ranked = variance.sort_values(ascending=False).reset_index()
ranked.columns = ["gene_id", "variance"]
ranked["rank"] = ranked.index + 1
ranked["percentile"] = ranked["rank"] / len(ranked) * 100

ranked.to_csv("TANK_filtered_ranking.csv", index=False)

# 查找关键靶点
targets = {
    "CLDN18.2": "ENSG00000066405",
    "HER2":     "ENSG00000141736",
    "EGFR":     "ENSG00000146648",
    "MUC2":     "ENSG00000198788",
    "OLFM4":    "ENSG00000102837",
}

print("\n=== 关键靶点排名（过滤后）===")
for name, eid in targets.items():
    row = ranked[ranked["gene_id"].str.contains(eid)]
    if len(row) > 0:
        r = row.iloc[0]
        print(f"{name}: 排名 {int(r['rank'])} / {len(ranked)}, 前 {r['percentile']:.2f}%, 方差 {r['variance']:.4f}")
    else:
        print(f"{name}: 未找到")

# Top10
print("\n=== 过滤后 Top 10 ===")
print(ranked.head(10)[["rank","gene_id","variance"]].to_string())
