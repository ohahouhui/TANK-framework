import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("[INFO] 正在加载数据，请稍等...")
df = pd.read_csv("TCGA-STAD.star_counts.tsv.gz", sep="\t", index_col=0, compression="gzip")

print(f"[OK] 数据加载完成，共 {df.shape[0]} 个基因，{df.shape[1]} 个样本")

# 直接用原始count值计算方差
variance = df.var(axis=1)
ranked = variance.sort_values(ascending=False).reset_index()
ranked.columns = ["gene_id", "variance"]
ranked["rank"] = ranked.index + 1
ranked["percentile"] = ranked["rank"] / len(ranked) * 100

# 保存完整排名
ranked.to_csv("TANK_full_ranking.csv", index=False)
print(f"[OK] 完整排名已保存到 TANK_full_ranking.csv")

# 查找CLDN18.2
cldn18_id = "ENSG00000066405"
result = ranked[ranked["gene_id"].str.contains(cldn18_id)]

if len(result) > 0:
    row = result.iloc[0]
    print(f"\n=== CLDN18.2 结果 ===")
    print(f"排名: {int(row['rank'])} / {len(ranked)}")
    print(f"前百分比: {row['percentile']:.4f}%")
    print(f"方差: {row['variance']:.4f}")
else:
    print("[WARN] 未找到CLDN18.2")

# 同时查找HER2
her2_id = "ENSG00000141736"
result2 = ranked[ranked["gene_id"].str.contains(her2_id)]
if len(result2) > 0:
    row2 = result2.iloc[0]
    print(f"\n=== HER2 结果 ===")
    print(f"排名: {int(row2['rank'])} / {len(ranked)}")
    print(f"前百分比: {row2['percentile']:.4f}%")
    print(f"方差: {row2['variance']:.4f}")

# Top20
print(f"\n=== Top 20 高方差基因 ===")
print(ranked.head(20)[["rank","gene_id","variance"]].to_string())