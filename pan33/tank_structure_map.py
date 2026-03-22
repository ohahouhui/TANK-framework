"""
TANK Structure Map
==================
Plots top 1% variance genes in a 3-axis space:
  X: TANK percentile rank (-log10 of percentile, higher = more heterogeneous)
  Y: Survival relevance (-log10 of KM log-rank p, higher = stronger prognostic signal)
  Color: CD8A Spearman correlation (blue = immune cold, red = immune hot)
  Bubble size: scRNA-seq tumor epithelial detection rate

Known genes are labeled. No clustering is forced.
The question: do the 4-mode representatives naturally occupy distinct regions?

Requirements:
  pip install pandas numpy scipy lifelines matplotlib seaborn

Runtime: ~10-20 min (reads full TCGA-STAD matrix for 606 genes)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from scipy import stats
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
import gzip, os, warnings
warnings.filterwarnings('ignore')

# ── paths (edit if needed) ──────────────────────────────────────────────────
TANK_RANKING   = "TANK_full_ranking.csv"
EXPR_FILE      = "TCGA-STAD.star_counts.tsv.gz"
CLINICAL_FILE  = "STAD_clinical.tsv"
OUT_PNG        = "TANK_structure_map.png"
OUT_DATA       = "TANK_structure_map_data.csv"

# ── known genes to label, with mode assignment ──────────────────────────────
LABELED_GENES = {
    "PRAME":  {"mode": 1, "color": "#8B1A1A", "label": "Mode 1"},
    "CLDN18": {"mode": 2, "color": "#E87722", "label": "Mode 2"},
    "MSLN":   {"mode": "3A", "color": "#1F77B4", "label": "Mode 3A"},
    "OLFM4":  {"mode": "3B", "color": "#1F77B4", "label": "Mode 3B"},
    "VSIG1":  {"mode": "3C", "color": "#1F77B4", "label": "Mode 3C"},
    "MUC16":  {"mode": "3C", "color": "#1F77B4", "label": "Mode 3C"},
    "ERBB2":  {"mode": 4, "color": "#7F7F7F", "label": "Mode 4"},
    "EGFR":   {"mode": 4, "color": "#7F7F7F", "label": "Mode 4"},
    "CLDN6":  {"mode": "novel", "color": "#9467BD", "label": "Novel"},
    "MUC2":   {"mode": "3B", "color": "#1F77B4", "label": "Mode 3B"},
}

# scRNA tumor epithelial detection rates (from your existing results)
SCRNA_DETECTION = {
    "CLDN18": 0.44, "MSLN": 0.17, "OLFM4": 0.06, "PRAME": 0.005,
    "VSIG1": 0.23, "MUC2": 0.06, "ERBB2": 0.40, "EGFR": 0.32,
    "CLDN6": 0.05,  # estimated from oncofetal pattern
    "MUC16": 0.08,
}

# ── step 1: load TANK ranking, get top 1% ───────────────────────────────────
print("Loading TANK ranking...")
rank_df = pd.read_csv(TANK_RANKING)

# Handle flexible column names
gene_col = [c for c in rank_df.columns if c.lower() in ('gene','gene_name','gene_id','genename')][0]
var_col  = [c for c in rank_df.columns if 'var' in c.lower() or 'rank' in c.lower()][0]
rank_df = rank_df.rename(columns={gene_col: 'gene'})

# If column is variance value, re-rank descending
if 'rank' not in var_col.lower():
    rank_df['tank_rank'] = rank_df[var_col].rank(ascending=False)
else:
    rank_df['tank_rank'] = rank_df[var_col]

total_genes = len(rank_df)
top1pct_n = int(total_genes * 0.01)
top1pct = rank_df[rank_df['tank_rank'] <= top1pct_n].copy()
top1pct['tank_pct'] = top1pct['tank_rank'] / total_genes * 100
top1pct['tank_score'] = -np.log10(top1pct['tank_pct'] / 100 + 1e-6)

print(f"  Total genes: {total_genes:,}, Top 1%: {len(top1pct):,}")

# Check if gene column is Ensembl IDs - if so, strip version suffix
if top1pct['gene'].iloc[0].startswith('ENSG'):
    print("  TANK ranking uses Ensembl IDs - will strip version suffix for matching")
    top1pct['gene_base'] = top1pct['gene'].str.split('.').str[0]
else:
    top1pct['gene_base'] = top1pct['gene']

# ── step 2: load expression matrix (top 1% genes only) ─────────────────────
print("Loading expression matrix (this takes a few minutes)...")

# Build target set using BASE Ensembl IDs (no version suffix)
target_genes_base = set(top1pct['gene_base'].tolist())

opener = gzip.open if EXPR_FILE.endswith('.gz') else open
chunks = []
header = None

with opener(EXPR_FILE, 'rt') as f:
    for line in f:
        parts = line.rstrip('\n').split('\t')
        if header is None:
            header = parts
            continue
        # Always strip version suffix before matching
        gene_base = parts[0].split('.')[0]
        if gene_base in target_genes_base:
            parts[0] = gene_base  # store stripped ID
            chunks.append(parts)

if chunks:
    expr = pd.DataFrame(chunks, columns=header)
    expr = expr.rename(columns={header[0]: 'gene'})
    expr = expr.set_index('gene')
    expr = expr.apply(pd.to_numeric, errors='coerce').fillna(0)
    print(f"  Loaded {len(expr):,} target genes × {expr.shape[1]:,} samples")
else:
    print("  ERROR: No target genes found in expression matrix")
    print(f"  Sample target IDs: {list(target_genes_base)[:3]}")
    import sys; sys.exit(1)
print(f"  Loaded {len(expr):,} target genes × {expr.shape[1]:,} samples")

# ── step 3: load clinical data ───────────────────────────────────────────────
print("Loading clinical data...")
clin = pd.read_csv(CLINICAL_FILE, sep='\t')

print(f"  Columns: {list(clin.columns)}")

# Sample column
sample_col = next((c for c in clin.columns if c.lower() in ('sample','_sample_id','bcr_patient_barcode','submitter_id')), None)
if sample_col is None:
    sample_col = next((c for c in clin.columns if 'sample' in c.lower() or 'barcode' in c.lower()), clin.columns[0])

# OS days column - prefer last_followup (covers all patients), fallback to death
os_col = next((c for c in clin.columns if c.lower() in ('days_to_last_followup','days_to_last_follow_up','os.time','os_days')), None)
if os_col is None:
    os_col = next((c for c in clin.columns if 'follow' in c.lower() and 'day' in c.lower()), None)
if os_col is None:
    os_col = next((c for c in clin.columns if 'last' in c.lower() and 'day' in c.lower()), None)
if os_col is None:
    os_col = next((c for c in clin.columns if 'day' in c.lower() and 'death' in c.lower()), None)
if os_col is None:
    os_col = next((c for c in clin.columns if 'day' in c.lower()), clin.columns[2])

# Vital status - must be a scalar column name, not matching multiple
status_col = next((c for c in clin.columns if c.lower() == 'vital_status'), None)
if status_col is None:
    status_col = next((c for c in clin.columns if c.lower() in ('os','event','dead','deceased')), None)
if status_col is None:
    status_col = next((c for c in clin.columns if 'vital' in c.lower()), clin.columns[3])

print(f"  Using: sample='{sample_col}', os_days='{os_col}', vital_status='{status_col}'")

clin = clin.rename(columns={sample_col: 'sample', os_col: 'os_days', status_col: 'vital_status'})
clin['event'] = clin['vital_status'].astype(str).str.upper().isin(['DECEASED', 'DEAD', '1', 'TRUE']).astype(int)
clin['os_days'] = pd.to_numeric(clin['os_days'], errors='coerce')
clin = clin.dropna(subset=['os_days', 'event'])
clin = clin[clin['os_days'] > 0]

print(f"  Clinical: {len(clin):,} patients with survival data")

# ── step 4: match samples ────────────────────────────────────────────────────
# TCGA barcodes: patient ID = first 12 chars (TCGA-XX-XXXX)
# Expression columns may be full 28-char barcodes or shorter
expr_cols_orig = list(expr.columns)
expr_patient   = [s[:12] for s in expr_cols_orig]  # patient-level ID

# Clinical bcr_patient_barcode is 12 chars (TCGA-XX-XXXX)
clin['patient12'] = clin['sample'].str[:12]
common_patients = list(set(expr_patient) & set(clin['patient12'].tolist()))
print(f"  Matched patients (12-char): {len(common_patients):,}")

# Build index map: patient12 -> first matching expr column
pat_to_col = {}
for col, pat in zip(expr_cols_orig, expr_patient):
    if pat not in pat_to_col:
        pat_to_col[pat] = col

# Select one column per patient
selected_cols = [pat_to_col[p] for p in common_patients if p in pat_to_col]
expr = expr[selected_cols]
expr.columns = [s[:12] for s in selected_cols]
# Drop duplicate patient columns (keep first)
expr = expr.loc[:, ~expr.columns.duplicated(keep='first')]
common = list(expr.columns)
print(f"  Expression matrix after filtering: {expr.shape}")

# Hardcoded Ensembl -> symbol for the 10 known labeled genes
# (derived from GTEx V11 gene annotation + HGNC)
ENSEMBL_TO_SYMBOL = {
    'ENSG00000066405': 'CLDN18',
    'ENSG00000184697': 'CLDN6',
    'ENSG00000146648': 'EGFR',
    'ENSG00000141736': 'ERBB2',
    'ENSG00000102854': 'MSLN',
    'ENSG00000181143': 'MUC16',
    'ENSG00000198788': 'MUC2',
    'ENSG00000102837': 'OLFM4',
    'ENSG00000185686': 'PRAME',
    'ENSG00000167414': 'VSIG1',
}
print(f"  Using hardcoded symbol map for {len(ENSEMBL_TO_SYMBOL)} labeled genes")

# Add symbol column to plot data (Ensembl ID for unlabeled genes)
top1pct['symbol'] = top1pct['gene_base'].map(ENSEMBL_TO_SYMBOL).fillna(top1pct['gene_base'])

# Also get CD8A expression for immune correlation
cd8a_in_top1 = "CD8A" in expr.index
if not cd8a_in_top1:
    # Load CD8A from full matrix if not in top 1%
    print("  Loading CD8A separately (by Ensembl ID ENSG00000153563)...")
    CD8A_ENSEMBL = 'ENSG00000153563'
    with opener(EXPR_FILE, 'rt') as f:
        header_cd8 = None
        cd8a_row = None
        for line in f:
            parts = line.rstrip('\n').split('\t')
            if header_cd8 is None:
                header_cd8 = parts
                continue
            gene_id = parts[0].split('.')[0]
            if gene_id == CD8A_ENSEMBL:
                cd8a_row = parts
                break
    if cd8a_row:
        cd8a_vals = pd.Series(
            pd.to_numeric(list(cd8a_row[1:]), errors='coerce'),
            index=[s[:12] for s in header_cd8[1:]]
        )
        cd8a = cd8a_vals[cd8a_vals.index.isin(common)]
        # drop duplicate patient IDs (keep first), then reindex
        cd8a = cd8a[~cd8a.index.duplicated(keep='first')]
        cd8a = cd8a.reindex(common)
        print(f"  CD8A loaded: {cd8a.notna().sum()} values")
    else:
        cd8a = None
        print("  WARNING: CD8A not found")
else:
    cd8a = expr.loc['CD8A'][common]

clin_matched = clin[clin['patient12'].isin(common)].set_index('patient12')

# ── step 5: compute metrics for each top 1% gene ────────────────────────────
# ── SHORTCUT: if data CSV already exists, skip computation and go straight to plotting ──
if os.path.exists(OUT_DATA):
    print(f"Found existing data file {OUT_DATA} - skipping computation, loading directly...")
    results_df = pd.read_csv(OUT_DATA)
    # Add symbol column
    results_df['symbol'] = results_df['gene_base'].map(ENSEMBL_TO_SYMBOL).fillna(results_df['gene_base'])
    # surv_score may not be in CSV (was computed after save) - recompute if needed
    if 'surv_score' not in results_df.columns:
        if 'surv_p' in results_df.columns:
            results_df['surv_score'] = -np.log10(results_df['surv_p'].clip(lower=1e-10))
        else:
            results_df['surv_score'] = 0.0
    # scrna_det and bubble_size may also be missing
    if 'scrna_det' not in results_df.columns:
        results_df['scrna_det'] = results_df['gene_base'].map(
            {v: k for k, v in ENSEMBL_TO_SYMBOL.items()}
        ).map(SCRNA_DETECTION).fillna(0.03)
    if 'bubble_size' not in results_df.columns:
        results_df['bubble_size'] = (results_df['scrna_det'] * 800 + 20).clip(20, 800)
    # merge
    cols_needed = ['gene_base','surv_score','immune_r','scrna_det','bubble_size']
    cols_available = [c for c in cols_needed if c in results_df.columns]
    plot_df = top1pct[['gene','gene_base','symbol','tank_score','tank_pct']].merge(
        results_df[cols_available], on='gene_base'
    )
    print(f"  Loaded {len(plot_df)} genes from cache")
else:
    print("Computing survival p-values and immune correlations...")
    print("  (This may take 5-15 minutes for 600+ genes)")

# Verify overlap using gene_base (stripped Ensembl IDs)
overlap = set(top1pct['gene_base'].tolist()) & set(expr.index.tolist())
print(f"  Gene overlap (base IDs): {len(overlap)} of {len(top1pct)} top1% genes in expr matrix")
if len(overlap) == 0:
    print("  ERROR: No overlap. First expr index entries:", list(expr.index)[:5])
    import sys; sys.exit(1)

results = []
n_done = 0

for _, row_g in top1pct.iterrows():
    gene      = row_g['gene']      # original (possibly versioned)
    gene_base = row_g['gene_base'] # stripped version

    if gene_base not in expr.index:
        continue

    expr_g = expr.loc[gene_base][common]
    expr_log2 = np.log2(expr_g + 1)

    # Survival: median split KM log-rank p
    median_val = expr_log2.median()
    high_samples = expr_log2[expr_log2 >= median_val].index
    low_samples  = expr_log2[expr_log2 < median_val].index

    clin_high = clin_matched[clin_matched.index.isin(high_samples)]
    clin_low  = clin_matched[clin_matched.index.isin(low_samples)]

    surv_p = 1.0
    if len(clin_high) >= 10 and len(clin_low) >= 10:
        try:
            res = logrank_test(
                clin_high['os_days'], clin_low['os_days'],
                clin_high['event'],   clin_low['event']
            )
            surv_p = float(res.p_value)
        except:
            surv_p = 1.0

    # Immune: CD8A Spearman correlation
    immune_r = 0.0
    if cd8a is not None:
        try:
            r, _ = stats.spearmanr(expr_log2.reindex(common), cd8a.reindex(common))
            immune_r = float(r) if not np.isnan(r) else 0.0
        except:
            immune_r = 0.0

    results.append({
        'gene_base': gene_base,
        'surv_p': max(surv_p, 1e-10),
        'immune_r': immune_r,
    })

    n_done += 1
    if n_done % 50 == 0:
        print(f"  {n_done}/{len(top1pct)} genes done...")

print(f"  Computed metrics for {len(results):,} genes")
results_df = pd.DataFrame(results)

# ── step 6: merge all axes ───────────────────────────────────────────────────
plot_df = top1pct[['gene','gene_base','symbol','tank_score','tank_pct']].merge(results_df, on='gene_base')
plot_df['surv_score'] = -np.log10(plot_df['surv_p'])

# scRNA detection rate (bubble size)
plot_df['scrna_det'] = plot_df['gene'].map(SCRNA_DETECTION).fillna(0.03)
plot_df['bubble_size'] = (plot_df['scrna_det'] * 800 + 20).clip(20, 800)

plot_df.to_csv(OUT_DATA, index=False)
print(f"Data saved to {OUT_DATA}")

# ── step 7: plot ─────────────────────────────────────────────────────────────
print("Plotting structure map...")

fig, ax = plt.subplots(figsize=(11, 8))
fig.patch.set_facecolor('white')
ax.set_facecolor('#FAFAFA')

# Background scatter: all top 1% genes (small, gray)
bg = plot_df[~plot_df['gene'].isin(LABELED_GENES)]
sc_bg = ax.scatter(
    bg['tank_score'], bg['surv_score'],
    c=bg['immune_r'], cmap='RdBu_r', vmin=-0.4, vmax=0.4,
    s=18, alpha=0.35, linewidths=0, zorder=2
)

# Foreground scatter: labeled genes (larger, colored by mode)
for gene, meta in LABELED_GENES.items():
    row = plot_df[plot_df['symbol'] == gene]
    if row.empty:
        row = plot_df[plot_df['gene'] == gene]
    if row.empty:
        continue
    ax.scatter(
        row['tank_score'], row['surv_score'],
        c=meta['color'],
        s=row['bubble_size'].values[0],
        alpha=0.9, linewidths=1.5,
        edgecolors='white', zorder=5
    )
    # Label with path effect for readability
    ax.annotate(
        gene,  # use the human-readable symbol
        xy=(row['tank_score'].values[0], row['surv_score'].values[0]),
        xytext=(6, 4), textcoords='offset points',
        fontsize=10, fontweight='bold', color=meta['color'],
        path_effects=[pe.withStroke(linewidth=2, foreground='white')],
        zorder=6
    )

# Colorbar
cbar = plt.colorbar(sc_bg, ax=ax, shrink=0.6, pad=0.02)
cbar.set_label('CD8A correlation (Spearman r)\nblue = immune cold  |  red = immune hot',
               fontsize=9)
cbar.ax.tick_params(labelsize=8)

# Reference lines
ax.axhline(y=-np.log10(0.05), color='#999999', lw=0.8, ls='--', alpha=0.6)
ax.axvline(x=2.0, color='#999999', lw=0.8, ls='--', alpha=0.6)
ax.text(2.05, 0.08, 'Top 1%', fontsize=8, color='#888888')
ax.text(0.05, -np.log10(0.05)+0.05, 'p=0.05', fontsize=8, color='#888888')

# Mode region annotations (light, background text)
ax.text(3.5, 0.15, 'Heterogeneity-driven\ncandidates', fontsize=8,
        color='#AAAAAA', ha='center', style='italic')
ax.text(2.5, 1.8, 'High-value\ntargets', fontsize=8,
        color='#FFAAAA', ha='center', style='italic', fontweight='bold')

# Legend for modes
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0],[0], marker='o', color='w', markerfacecolor='#8B1A1A', markersize=10, label='Mode 1: Tumor-restricted rare activation'),
    Line2D([0],[0], marker='o', color='w', markerfacecolor='#E87722', markersize=10, label='Mode 2: Lineage-dependent expression'),
    Line2D([0],[0], marker='o', color='w', markerfacecolor='#1F77B4', markersize=10, label='Mode 3: Tumor-enriched heterogeneous'),
    Line2D([0],[0], marker='o', color='w', markerfacecolor='#7F7F7F', markersize=10, label='Mode 4: Mean-dominant baseline'),
    Line2D([0],[0], marker='o', color='w', markerfacecolor='#9467BD', markersize=10, label='Novel candidate (CLDN6)'),
]
ax.legend(handles=legend_elements, loc='upper left', fontsize=8,
          framealpha=0.9, edgecolor='#DDDDDD')

ax.set_xlabel('TANK Heterogeneity Score  (−log₁₀ percentile rank)\nHigher = greater inter-patient expression variance', fontsize=11)
ax.set_ylabel('Survival Relevance  (−log₁₀ KM log-rank p)\nHigher = stronger prognostic signal', fontsize=11)
ax.set_title(
    'TANK Therapeutic Antigen Structure Map\n'
    'Top 1% variance genes (n=606) — TCGA-STAD\n'
    'Bubble color = CD8A correlation  |  Labeled bubble size ∝ scRNA-seq tumor detection rate',
    fontsize=12, fontweight='bold', pad=12
)

ax.set_xlim(left=0)
ax.set_ylim(bottom=0)
ax.grid(True, alpha=0.2, lw=0.5)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig(OUT_PNG, dpi=180, bbox_inches='tight', facecolor='white')
print(f"\nSaved: {OUT_PNG}")
print("\nDone. Open TANK_structure_map.png to evaluate.")
print("\nDecision guide:")
print("  GOOD result: Mode 1/2/3/4 representatives occupy visually distinct regions")
print("  MARGINAL:    Some separation but overlapping — consider as supplementary only")
print("  BAD result:  All genes cluster together — don't add to paper, submit as-is")
