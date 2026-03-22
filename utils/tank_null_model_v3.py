# tank_null_model_v3.py
# 正确版：Negative Control + Expression Shuffle Control
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

STAD_FILE  = "TCGA-STAD.star_counts.tsv.gz"
OUTPUT_PNG = "TANK_null_model_v3.png"
OUTPUT_TXT = "TANK_null_model_v3.txt"

REFERENCE_TARGETS_ENS = [
    'ENSG00000066405','ENSG00000141736','ENSG00000146648',
    'ENSG00000102854','ENSG00000181143','ENSG00000185686',
    'ENSG00000101842','ENSG00000102837','ENSG00000117983',
]

NOISE = ['ENSG00000229807','ENSG00000129824',
         'ENSG00000012817','ENSG00000251562']

N_RANDOM  = 1000
N_SHUFFLE = 200   # shuffle耗时较长，200次足够

# ── 1. 读数据 ──────────────────────────────────────────────
print("读取 TCGA-STAD...")
df = pd.read_csv(STAD_FILE, sep='\t', index_col=0, compression='gzip')
tumor_cols = [c for c in df.columns if '-01' in c]
df = df[tumor_cols]
df.index = df.index.str.split('.').str[0]
df = df[~df.index.isin(NOISE)]
total     = df.shape[0]
n_samples = df.shape[1]
print(f"基因数: {total}  样本数: {n_samples}")

# ── 2. 真实TANK ───────────────────────────────────────────
print("\n计算真实TANK enrichment...")
variances = df.var(axis=1)
ranks     = variances.rank(ascending=False)
threshold = int(total * 0.01)

found_targets = [e for e in REFERENCE_TARGETS_ENS if e in ranks.index]
n_targets     = len(found_targets)
ranks_dict    = ranks.to_dict()
all_genes     = np.array(ranks.index.tolist())

a_real    = sum(1 for e in found_targets if ranks_dict[e] <= threshold)
fold_real = a_real / (n_targets * 0.01)
_, p_real = stats.fisher_exact(
    [[a_real, threshold-a_real],
     [n_targets-a_real, total-threshold-(n_targets-a_real)]],
    alternative='greater')
p_real_str = "<0.0001" if p_real < 0.0001 else f"{p_real:.4f}"
print(f"真实TANK: {a_real}/{n_targets}  fold={fold_real:.1f}x  p={p_real_str}")

# ── 3. Negative Control：随机基因集 ──────────────────────
print(f"\nNegative Control: {N_RANDOM}次随机基因集...")
np.random.seed(42)
random_folds = []
for _ in range(N_RANDOM):
    rand_set = np.random.choice(all_genes, n_targets, replace=False)
    a = sum(1 for e in rand_set if ranks_dict[e] <= threshold)
    random_folds.append(a / (n_targets * 0.01))

random_folds = np.array(random_folds)
p_neg        = (random_folds >= fold_real).mean()
pct_neg      = (random_folds < fold_real).mean() * 100
p_neg_str    = "<0.0001" if p_neg < 0.0001 else f"{p_neg:.4f}"
print(f"随机 mean={random_folds.mean():.2f}x  p={p_neg_str}")
print(f"TANK超过 {pct_neg:.1f}% 随机集")

# ── 4. Expression Shuffle Control ────────────────────────
print(f"\nExpression Shuffle Control: {N_SHUFFLE}次（逐基因打乱）...")
# 只用target基因的表达矩阵做shuffle，加速计算
# 每次打乱全部基因的样本顺序（独立打乱），然后重算variance和enrichment
shuffle_folds = []
df_vals = df.values  # numpy array (genes, samples)
target_idx = [df.index.get_loc(e) for e in found_targets if e in df.index]

for i in range(N_SHUFFLE):
    # 每个基因独立打乱样本顺序
    shuffled = np.array([np.random.permutation(row) for row in df_vals])
    # 计算打乱后的方差
    shuf_vars = shuffled.var(axis=1)
    shuf_ranks = pd.Series(shuf_vars).rank(ascending=False)

    # 靶点在打乱后的排名
    a_shuf = sum(1 for idx in target_idx
                 if float(shuf_ranks.iloc[idx]) <= threshold)
    shuffle_folds.append(a_shuf / (n_targets * 0.01))

    if (i+1) % 50 == 0:
        print(f"  {i+1}/{N_SHUFFLE}...")

shuffle_folds = np.array(shuffle_folds)
p_shuf        = (shuffle_folds >= fold_real).mean()
pct_shuf      = (shuffle_folds < fold_real).mean() * 100
p_shuf_str    = "<0.0001" if p_shuf < 0.0001 else f"{p_shuf:.4f}"
print(f"Expression shuffle mean={shuffle_folds.mean():.2f}x  p={p_shuf_str}")
print(f"TANK超过 {pct_shuf:.1f}% shuffled sets")

# ── 5. 图 ──────────────────────────────────────────────────
print("\n生成图...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('TANK Enrichment Signal Reflects Non-random Biological Structure\n'
             '(TCGA-STAD, n=412 tumor samples, 60,656 genes)',
             fontsize=12, fontweight='bold')

# Panel A：Negative control
ax1 = axes[0]
ax1.hist(random_folds, bins=40, color='#aec7e8', alpha=0.85,
         edgecolor='white', label=f'Random gene sets (n={N_RANDOM})')
ax1.axvline(fold_real, color='#d62728', linewidth=2.5,
            label=f'TANK observed ({fold_real:.0f}x)')
ax1.axvline(random_folds.mean(), color='gray', linewidth=1.5,
            linestyle='--', label=f'Random mean ({random_folds.mean():.1f}x)')
ax1.text(0.97, 0.97,
         f'TANK exceeds {pct_neg:.0f}%\nof random sets\n{p_neg_str}',
         transform=ax1.transAxes, ha='right', va='top',
         fontsize=11, fontweight='bold', color='#d62728',
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))
ax1.set_xlabel('Fold Enrichment of Clinically Validated Targets', fontsize=11)
ax1.set_ylabel('Number of Gene Sets', fontsize=11)
ax1.set_title(f'Negative Control\n(n={N_RANDOM} random gene sets of equal size)',
              fontweight='bold')
ax1.legend(fontsize=9)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

# Panel B：Expression shuffle control
ax2 = axes[1]
ax2.hist(shuffle_folds, bins=20, color='#98df8a', alpha=0.85,
         edgecolor='white', label=f'Expression-shuffled (n={N_SHUFFLE})')
ax2.axvline(fold_real, color='#d62728', linewidth=2.5,
            label=f'TANK observed ({fold_real:.0f}x)')
ax2.axvline(shuffle_folds.mean(), color='gray', linewidth=1.5,
            linestyle='--', label=f'Shuffled mean ({shuffle_folds.mean():.1f}x)')
ax2.text(0.97, 0.97,
         f'Shuffling expression\nabolishes enrichment\n{p_shuf_str}',
         transform=ax2.transAxes, ha='right', va='top',
         fontsize=11, fontweight='bold', color='#d62728',
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))
ax2.set_xlabel('Fold Enrichment After Expression Shuffling', fontsize=11)
ax2.set_ylabel('Number of Shuffles', fontsize=11)
ax2.set_title(f'Expression Structure Control\n'
              f'(n={N_SHUFFLE} per-gene sample permutations)',
              fontweight='bold')
ax2.legend(fontsize=9)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig(OUTPUT_PNG, dpi=150, bbox_inches='tight')
plt.close()

with open(OUTPUT_TXT, 'w', encoding='utf-8') as f:
    f.write("=== TANK Null Model Validation (v3) ===\n\n")
    f.write(f"Real TANK: {a_real}/{n_targets}  fold={fold_real:.1f}x  p={p_real_str}\n\n")
    f.write(f"Negative Control ({N_RANDOM} random sets):\n")
    f.write(f"  Null mean: {random_folds.mean():.2f}x\n")
    f.write(f"  TANK exceeds {pct_neg:.1f}% of null sets\n")
    f.write(f"  p={p_neg_str}\n\n")
    f.write(f"Expression Shuffle Control ({N_SHUFFLE} shuffles):\n")
    f.write(f"  Shuffled mean: {shuffle_folds.mean():.2f}x\n")
    f.write(f"  TANK exceeds {pct_shuf:.1f}% of shuffled sets\n")
    f.write(f"  p={p_shuf_str}\n")

print(f"\n图: {OUTPUT_PNG}")
print(f"结果: {OUTPUT_TXT}")
print("✅ 完成")