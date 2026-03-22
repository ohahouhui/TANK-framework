"""
Check CRIPTO's DepMap dep_rate in the new full-symbol-map framework
Also find top dep_rate genes in TANK-only for paper framing
"""

import pandas as pd
import numpy as np
from pathlib import Path

BASE = r"C:\Users\surface\Desktop\TANK_rerun"

# Load symbol map
sym_map_df = pd.read_csv(f"{BASE}\\TANK_full_symbol_map.csv")
sym_map = dict(zip(sym_map_df.gene_id, sym_map_df.symbol))

# Load venn sets
sets_df = pd.read_csv(f"{BASE}\\TANK_paper4_venn_sets.csv")
tank_only = sets_df[sets_df.set == "TANK_only"]["gene_id"].tolist()
deg_only  = sets_df[sets_df.set == "DEG_only"]["gene_id"].tolist()

# Load DepMap
print("Loading DepMap...")
dep = pd.read_csv(f"{BASE}\\CRISPRGeneEffect.csv", index_col=0)
dep.columns = [c.split(" ")[0] for c in dep.columns]

# Compute dep_rate for ALL TANK-only genes
print("Computing dep rates for TANK-only genes...")
results = []
for gid in tank_only:
    sym = sym_map.get(str(gid), "")
    if sym and sym in dep.columns:
        scores = dep[sym].dropna()
        dep_rate = float((scores < -0.2).mean())
        mean_chronos = float(scores.mean())
        results.append({
            "gene_id": gid,
            "symbol": sym,
            "dep_rate": dep_rate,
            "mean_chronos": mean_chronos,
            "n_lines": len(scores),
        })

df_dep = pd.DataFrame(results).sort_values("dep_rate", ascending=False)

print(f"\nTANK-only genes with DepMap data: {len(df_dep)}")
print(f"\nTop 20 TANK-only genes by dep_rate:")
print(f"{'Rank':<5} {'Symbol':<16} {'dep_rate':>10} {'mean_chronos':>14}")
print("-"*50)
for i, (_, row) in enumerate(df_dep.head(20).iterrows(), 1):
    marker = " ← CRIPTO" if row.symbol == "TDGF1" else ""
    print(f"{i:<5} {row.symbol:<16} {row.dep_rate:>10.4f} {row.mean_chronos:>14.4f}{marker}")

# CRIPTO specifically
cripto = df_dep[df_dep.symbol == "TDGF1"]
if not cripto.empty:
    rank = df_dep.index.get_loc(cripto.index[0]) + 1
    pct  = rank / len(df_dep) * 100
    r    = cripto.iloc[0]
    print(f"\nCRIPTO (TDGF1):")
    print(f"  dep_rate (fraction lines < -0.2): {r.dep_rate:.4f}")
    print(f"  mean Chronos: {r.mean_chronos:.4f}")
    print(f"  Rank in TANK-only: {rank}/{len(df_dep)} (top {pct:.1f}%)")
else:
    print("\nCRIPTO not found in TANK-only DepMap results")
    # Check if it's in the full DepMap
    if "TDGF1" in dep.columns:
        scores = dep["TDGF1"].dropna()
        print(f"  TDGF1 in DepMap: dep_rate={float((scores<-0.2).mean()):.4f}, "
              f"mean={float(scores.mean()):.4f}")
    else:
        print("  TDGF1 not in DepMap columns")

# Distribution summary
print(f"\nTANK-only dep_rate distribution:")
print(f"  Mean   : {df_dep.dep_rate.mean():.4f}")
print(f"  Median : {df_dep.dep_rate.median():.4f}")
print(f"  >30%   : {(df_dep.dep_rate > 0.3).sum()} genes ({(df_dep.dep_rate>0.3).mean()*100:.1f}%)")
print(f"  >50%   : {(df_dep.dep_rate > 0.5).sum()} genes ({(df_dep.dep_rate>0.5).mean()*100:.1f}%)")
print(f"  >70%   : {(df_dep.dep_rate > 0.7).sum()} genes ({(df_dep.dep_rate>0.7).mean()*100:.1f}%)")

# Key paper framing question:
# Among TANK-only genes with HIGH dep_rate (>50%), are they still low-mean?
# This would identify the "anomalies" — heterogeneous AND essential
print("\n--- TANK-only genes with dep_rate > 50% (top tier) ---")
top_dep = df_dep[df_dep.dep_rate > 0.5]
print(f"Count: {len(top_dep)}")
if len(top_dep) > 0:
    print(f"\n{'Symbol':<16} {'dep_rate':>10} {'mean_chronos':>14}")
    print("-"*45)
    for _, row in top_dep.head(20).iterrows():
        print(f"{row.symbol:<16} {row.dep_rate:>10.4f} {row.mean_chronos:>14.4f}")

# DEG-only dep rate top genes (for comparison)
print("\n--- DEG-only top dep_rate genes (comparison) ---")
deg_results = []
for gid in deg_only:
    sym = sym_map.get(str(gid), "")
    if sym and sym in dep.columns:
        scores = dep[sym].dropna()
        dep_rate = float((scores < -0.2).mean())
        deg_results.append({"symbol": sym, "dep_rate": dep_rate,
                            "mean_chronos": float(scores.mean())})

df_deg_dep = pd.DataFrame(deg_results).sort_values("dep_rate", ascending=False)
print(f"Top 10 DEG-only genes by dep_rate:")
for _, row in df_deg_dep.head(10).iterrows():
    print(f"  {row.symbol:<16} dep_rate={row.dep_rate:.4f}  chronos={row.mean_chronos:.4f}")

print("\nDone.")
