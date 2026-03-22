import pandas as pd
import numpy as np

df = pd.read_csv(r"C:\Users\surface\Desktop\TANK_rerun\TANK_pan33_top1pct_matrix.csv", index_col=0)
print("Shape:", df.shape)
print("\nValue stats:")
vals = df.values.flatten()
vals = vals[~np.isnan(vals)]
print(f"  min={vals.min():.4f}  max={vals.max():.4f}  mean={vals.mean():.4f}")
print(f"  Values <= 0.01: {(vals <= 0.01).sum()}")
print(f"  Values <= 1.0:  {(vals <= 1.0).sum()}")

print("\nGenes in top1% per threshold:")
for thresh in [0.01, 0.05, 0.10, 1.0]:
    n = (df[df.columns[:-1]] <= thresh).any(axis=1).sum()
    print(f"  threshold={thresh}: {n} genes")

print("\nTop 10 genes by n_cancers_hit (threshold=0.01):")
cancer_cols = [c for c in df.columns if c != "n_cancers_top1pct"]
hits = (df[cancer_cols] <= 0.01).sum(axis=1).sort_values(ascending=False)
print(hits.head(10))

print("\nColumn n_cancers_top1pct sample (if exists):")
if "n_cancers_top1pct" in df.columns:
    print(df["n_cancers_top1pct"].describe())
    print(f"  Genes with n_cancers >= 1: {(df['n_cancers_top1pct'] >= 1).sum()}")
    print(f"  Genes with n_cancers >= 3: {(df['n_cancers_top1pct'] >= 3).sum()}")
