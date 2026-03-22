# tank_vs_mad_v3.py
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

STAD_FILE  = "TCGA-STAD.star_counts.tsv.gz"
OUTPUT_PNG = "TANK_vs_MAD_v3.png"

GENE_MAP = {
    'ENSG00000066405': 'CLDN18',
    'ENSG00000141736': 'ERBB2',
    'ENSG00000146648': 'EGFR',
    'ENSG00000102854': 'MSLN',
    'ENSG00000181143': 'MUC16',
    'ENSG00000185686': 'PRAME',
    'ENSG00000101842': 'VSIG1',
    'ENSG00000102837': 'OLFM4',
    'ENSG00000117983': 'MUC5B',
}

NOISE_ENSEMBL = ['ENSG00000229807','ENSG00000129824',
                 'ENSG00000012817','ENSG00000251562']

# 读数据
print("读取 TCGA-STAD...")
df = pd.read_csv(STAD_FILE, sep='\t', index_col=0, compression='gzip')
tumor_cols = [c for c in df.columns if '-01' in c]
df = df[tumor_cols]
df.index = df.index.str.split('.').str[0]
df = df[~df.index.isin(NOISE_ENSEMBL)]
total = df.shape[0]

# 四种方法
tank_rank = df.var(axis=1).rank(ascending=False)
mad_rank  = df.apply(lambda x: np.median(np.abs(x - np.median(x))), axis=1).rank(ascending=False)
cv_rank   = (df.std(axis=1) / (df.mean(axis=1) + 1e-6)).rank(ascending=False)
log2_rank = np.log2(df + 1).var(axis=1).rank(ascending=False)

methods = {
    'TANK\n(raw var)': tank_rank,
    'MAD':             mad_rank,
    'CV\n(SD/mean)':   cv_rank,
    'Log2\nvar':       log2_rank,
}

results = {m: {} for m in methods}
for ens, gene in GENE_MAP.items():
    for mname, ranks in methods.items():
        if ens in ranks.index:
            results[mname][gene] = int(ranks[ens]) / total * 100

# Enrichment
found_ens = [e for e in GENE_MAP if e in tank_rank.index]
n = len(found_ens)

def enrichment(rank_series, found, total, pct=1):
    threshold = int(total * pct / 100)
    a = sum(1 for e in found if int(rank_series[e]) <= threshold)
    b, c, d = threshold-a, n-a, total-threshold-(n-a)
    _, p = stats.fisher_exact([[a,b],[c,d]], alternative='greater')
    return a/(n*pct/100) if n > 0 else 0, p, a

enrich_results = {}
for mname, ranks in methods.items():
    fold, p, hits = enrichment(ranks, found_ens, total)
    enrich_results[mname] = {'fold': fold, 'p': p, 'hits': hits}

# 图
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle('TANK vs Alternative Heterogeneity Metrics\n'
             'Systematic Comparison for Therapeutic Target Prioritization (TCGA-STAD, n=448)',
             fontsize=12, fontweight='bold')

colors = ['#d62728','#ff7f0e','#1f77b4','#2ca02c']
method_labels = ['TANK\n(raw var)', 'MAD', 'CV\n(SD/mean)', 'Log2\nvar']

# 左图：Y轴限制在25%，截断的柱子加箭头标注
ax = axes[0]
key_genes = list(GENE_MAP.values())
x = np.arange(len(key_genes))
w = 0.2
YLIM = 25

for mi, (mname, ranks) in enumerate(methods.items()):
    pcts = [results[mname].get(gene, 0) for gene in key_genes]
    # 截断到YLIM
    pcts_plot = [min(p, YLIM*0.98) for p in pcts]
    bars = ax.bar(x + mi*w - 1.5*w, pcts_plot, w,
                  color=colors[mi], alpha=0.85,
                  label=method_labels[mi])
    # 超出范围的加文字标注
    for i, (bar, orig) in enumerate(zip(bars, pcts)):
        if orig > YLIM:
            ax.text(bar.get_x() + bar.get_width()/2, YLIM - 1.5,
                    f'{orig:.0f}%↑', ha='center', fontsize=6,
                    color='white', fontweight='bold', rotation=90)

ax.axhline(1, color='red', linestyle='--', linewidth=1.5,
           alpha=0.8, label='Top 1% threshold')
ax.set_xticks(x)
ax.set_xticklabels(key_genes, rotation=30, ha='right', fontsize=9)
ax.set_ylabel('Percentile Rank (lower = better)', fontsize=11)
ax.set_title('Target Prioritization by Four Methods\n(Y-axis capped at 25%; truncated values labeled)',
             fontweight='bold', fontsize=10)
ax.set_ylim(0, YLIM)
ax.legend(fontsize=8, loc='upper left')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# 右图：enrichment
ax2 = axes[1]
folds = [enrich_results[m]['fold'] for m in methods]
ps    = [enrich_results[m]['p']    for m in methods]
hits  = [enrich_results[m]['hits'] for m in methods]

bars2 = ax2.bar(method_labels, folds, color=colors,
                alpha=0.85, edgecolor='white', linewidth=1.5)
ax2.axhline(1, color='gray', linestyle='--', linewidth=1.2)

for bar, fold, p, hit in zip(bars2, folds, ps, hits):
    p_str = 'p<0.0001' if p < 0.0001 else f'p={p:.4f}'
    if fold > 2:
        ax2.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() * 0.5,
                 f'{fold:.0f}x\n({hit}/{n})',
                 ha='center', va='center', fontsize=10,
                 fontweight='bold', color='white')
    ax2.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.8,
             p_str, ha='center', fontsize=8, color='#444')

ax2.set_ylabel('Fold Enrichment of Known Targets (Top 1%)', fontsize=11)
ax2.set_title('Which Method Best Recovers\nClinically Validated Targets?', fontweight='bold')
ax2.set_ylim(0, max(folds) * 1.3)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig(OUTPUT_PNG, dpi=150, bbox_inches='tight')
plt.close()
print(f"图: {OUTPUT_PNG}")
print("✅ 完成")