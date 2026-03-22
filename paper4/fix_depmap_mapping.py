"""
Fix DepMap mapping for Paper 4
Diagnose why DEG-only gets 0/2009 matches, then fix.
"""

import pandas as pd
import numpy as np
from pathlib import Path

BASE = r"C:\Users\surface\Desktop\TANK_rerun"

# Load the venn sets saved by paper4 script
sets_df = pd.read_csv(f"{BASE}\\TANK_paper4_venn_sets.csv")
print(f"Sets loaded: {sets_df.set.value_counts().to_dict()}")

deg_only = sets_df[sets_df.set == "DEG_only"]["gene_id"].tolist()
tank_only = sets_df[sets_df.set == "TANK_only"]["gene_id"].tolist()
overlap   = sets_df[sets_df.set == "Overlap"]["gene_id"].tolist()

print(f"\nDEG-only sample IDs (first 5): {deg_only[:5]}")
print(f"TANK-only sample IDs (first 5): {tank_only[:5]}")

# Load DepMap
print("\nLoading DepMap...")
dep = pd.read_csv(f"{BASE}\\CRISPRGeneEffect.csv", index_col=0)
dep.columns = [c.split(" ")[0] for c in dep.columns]  # extract symbol
print(f"DepMap shape: {dep.shape}")
print(f"DepMap column sample: {list(dep.columns[:5])}")

# Load annotated file for Ensembl->symbol mapping
ann_path = f"{BASE}\\TANK_candidates_annotated.csv"
ann = pd.read_csv(ann_path)
print(f"\nAnnotated file columns: {list(ann.columns)}")
print(f"Annotated shape: {ann.shape}")

# Build symbol map from annotated file
sym_map = {}
if "gene_id_base" in ann.columns and "symbol" in ann.columns:
    for _, row in ann.iterrows():
        if pd.notna(row.get("symbol")) and str(row["symbol"]).strip():
            sym_map[str(row["gene_id_base"])] = str(row["symbol"])
print(f"Symbol map from annotated: {len(sym_map)} entries")

# Check how many DEG-only genes are in the annotated file
deg_in_ann = [g for g in deg_only if g in sym_map]
print(f"\nDEG-only genes in annotated file: {len(deg_in_ann)}/{len(deg_only)}")

# The problem: DEG-only genes were built from TCGA (Ensembl IDs),
# but TANK_candidates_annotated.csv only has the ~2113 TANK candidates.
# DEG-only genes are NOT in the annotated file → no symbol → 0 DepMap matches.

# Solution: use mygene.info to get symbols for DEG-only genes,
# OR use a pre-built Ensembl->symbol mapping from the GTEx/TCGA annotation.

# Quick fix: try to match DEG-only gene IDs directly as symbols in DepMap
# (some IDs might already be symbols)
direct_matches = [g for g in deg_only if g in dep.columns]
print(f"DEG-only direct matches in DepMap (as-is): {len(direct_matches)}")

# Try loading the gene annotation from TCGA star_counts header
# (the file has ENSG IDs, so we need an external map)
# Best approach: use mygene.info batch query

print("\n--- Building comprehensive Ensembl->Symbol map via mygene.info ---")
import requests, time

all_ensembl_ids = list(set(deg_only + tank_only + overlap))
print(f"Total unique Ensembl IDs to map: {len(all_ensembl_ids)}")

# Check if we already have a gene_annotations file from cross-system explorer
ann_file = f"{BASE}\\TANK_gene_annotations.csv"
if Path(ann_file).exists():
    gene_ann = pd.read_csv(ann_file)
    existing_map = {}
    for _, row in gene_ann.iterrows():
        if pd.notna(row.get("symbol")) and str(row["symbol"]).strip():
            existing_map[str(row["gene_id"])] = str(row["symbol"])
    print(f"Existing gene annotations: {len(existing_map)} entries")
    
    # How many of our genes are already mapped?
    already_mapped = {g: existing_map[g] for g in all_ensembl_ids if g in existing_map}
    need_mapping = [g for g in all_ensembl_ids if g not in existing_map]
    print(f"Already mapped: {len(already_mapped)}")
    print(f"Still need mapping: {len(need_mapping)}")
else:
    existing_map = {}
    need_mapping = all_ensembl_ids
    print("No existing annotation file found")

# Batch query mygene.info for remaining genes
print(f"\nQuerying mygene.info for {len(need_mapping)} genes (in batches of 500)...")
new_map = {}
BATCH = 500
batches = [need_mapping[i:i+BATCH] for i in range(0, len(need_mapping), BATCH)]

for bi, batch in enumerate(batches):
    print(f"  Batch {bi+1}/{len(batches)}...")
    try:
        resp = requests.post(
            "https://mygene.info/v3/gene",
            json={"ids": batch, "fields": "symbol", "species": "human"},
            timeout=30
        )
        if resp.status_code == 200:
            for item in resp.json():
                gid = item.get("query", "")
                sym = item.get("symbol", "")
                if sym:
                    new_map[gid] = sym
        time.sleep(0.5)
    except Exception as e:
        print(f"  [ERROR] {e}")

print(f"New mappings fetched: {len(new_map)}")

# Combine all mappings
full_map = {**existing_map, **new_map, **sym_map}
print(f"Full symbol map: {len(full_map)} entries")

# Save for reuse
map_df = pd.DataFrame([{"gene_id": k, "symbol": v} for k, v in full_map.items()])
map_df.to_csv(f"{BASE}\\TANK_full_symbol_map.csv", index=False)
print(f"Saved: TANK_full_symbol_map.csv")

# Now recompute DepMap dependency rates
print("\n--- Recomputing DepMap dependency rates ---")

def dep_rate_for_set(gene_set, label):
    rates = []
    found = 0
    not_found_sample = []
    for gid in gene_set:
        sym = full_map.get(str(gid), "")
        if sym and sym in dep.columns:
            score = dep[sym]
            rate  = float((score < -0.2).mean())
            rates.append(rate)
            found += 1
        else:
            not_found_sample.append(gid)
    
    pct_found = found / len(gene_set) * 100
    print(f"\n  {label}: {found}/{len(gene_set)} ({pct_found:.1f}%) found in DepMap")
    if rates:
        print(f"    Mean dep rate : {np.mean(rates):.4f}")
        print(f"    Median dep rate: {np.median(rates):.4f}")
        print(f"    dep_rate > 30% : {sum(1 for r in rates if r > 0.3)}/{len(rates)} "
              f"({sum(1 for r in rates if r > 0.3)/len(rates)*100:.1f}%)")
        print(f"    dep_rate > 50% : {sum(1 for r in rates if r > 0.5)}/{len(rates)} "
              f"({sum(1 for r in rates if r > 0.5)/len(rates)*100:.1f}%)")
    if not_found_sample:
        print(f"    Sample not found: {not_found_sample[:3]}")
    return rates

rates_tank = dep_rate_for_set(tank_only, "TANK-only")
rates_deg  = dep_rate_for_set(deg_only,  "DEG-only")
rates_over = dep_rate_for_set(overlap,   "Overlap")

# Statistical test
if rates_tank and rates_deg:
    from scipy import stats
    stat, pval = stats.mannwhitneyu(rates_tank, rates_deg, alternative="two-sided")
    print(f"\n  Mann-Whitney (two-sided): p = {pval:.4e}")
    
    # Also test: fraction with dep > 0.3
    tank_high = sum(1 for r in rates_tank if r > 0.3)
    deg_high  = sum(1 for r in rates_deg  if r > 0.3)
    table = [[tank_high, len(rates_tank)-tank_high],
             [deg_high,  len(rates_deg) -deg_high]]
    or_fe, p_fe = stats.fisher_exact(table)
    print(f"  Fisher's exact (dep>30%): OR={or_fe:.2f}, p={p_fe:.4e}")

print("\nDone. Key numbers for Paper 4 DepMap section ready.")
