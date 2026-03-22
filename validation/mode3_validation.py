# mode3_validation.py
# Mode 3基因深度验证：MSLN, OLFM4, VSIG1, MUC16
import pandas as pd
import numpy as np
from scipy import stats
from lifelines import KaplanMeierFitter, CoxPHFitter
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings('ignore')

STAD_FILE     = "TCGA-STAD.star_counts.tsv.gz"
CLINICAL_FILE = "STAD_clinical.tsv"
PAN33_FILE    = "TANK_pan33_results.csv"
GEO_FILE      = "GSE26942_genesymbol.csv"
ACRG_FILE     = "GSE66229_genesymbol.csv"
OUTPUT_PNG    = "TANK_mode3_validation.png"
OUTPUT_TXT    = "TANK_mode3_validation.txt"

MODE3_GENES = {
    'ENSG00000102854': 'MSLN',
    'ENSG00000102837': 'OLFM4',
    'ENSG00000101842': 'VSIG1',
    'ENSG00000181143': 'MUC16',
}

IMMUNE_GENES = {
    'ENSG00000153563': 'CD8A',
    'ENSG00000198851': 'CD3D',
    'ENSG00000111537': 'IFNG',
    'ENSG00000120217': 'CD274',
    'ENSG00000117091': 'CD68',    # macrophage
    'ENSG00000116824': 'CD2',     # T cell
}

NOISE = ['ENSG00000229807','ENSG00000129824',
         'ENSG00000012817','ENSG00000251562']

# ── 1. 读TCGA-STAD ─────────────────────────────────────────
print("读取 TCGA-STAD...")
df = pd.read_csv(STAD_FILE, sep='\t', index_col=0, compression='gzip')
tumor_cols = [c for c in df.columns if '-01' in c]
df = df[tumor_cols]
df.index = df.index.str.split('.').str[0]
df = df[~df.index.isin(NOISE)]
print(f"  {df.shape[0]} 基因 × {df.shape[1]} 样本")

# 读临床数据
clin = pd.read_csv(CLINICAL_FILE, sep='\t', index_col=0)
print(f"  临床数据: {clin.shape[0]} 样本")

# ── 2. 读pan33结果 ─────────────────────────────────────────
print("读取泛癌种排名...")
pan33 = pd.read_csv(PAN33_FILE)
print(f"  {pan33.shape}")
print(f"  列名: {pan33.columns.tolist()[:6]}")

# ── 3. 读外部队列 ──────────────────────────────────────────
print("读取外部队列...")
geo  = pd.read_csv(GEO_FILE,  index_col=0)
acrg = pd.read_csv(ACRG_FILE, index_col=0)
geo.index  = geo.index.astype(str).str.upper().str.strip()
acrg.index = acrg.index.astype(str).str.upper().str.strip()
print(f"  GEO: {geo.shape}  ACRG: {acrg.shape}")

# ── 4. 每个基因分析 ────────────────────────────────────────
results = {}

for ens, gene in MODE3_GENES.items():
    print(f"\n=== {gene} ===")
    r = {}

    # 4a. TANK rank in TCGA-STAD
    if ens in df.index:
        expr = df.loc[ens].values.astype(float)
        all_vars = df.var(axis=1)
        gene_var = float(all_vars[ens])
        rank = int((all_vars > gene_var).sum()) + 1
        pct  = rank / len(all_vars) * 100
        r['stad_rank'] = rank
        r['stad_pct']  = pct
        r['stad_var']  = gene_var
        print(f"  STAD TANK rank: {rank}/{len(all_vars)} top {pct:.2f}%")

    # 4b. 泛癌种排名（从pan33结果）
    if pan33 is not None and 'gene_name' in pan33.columns:
        gene_pan = pan33[pan33['gene_name'] == gene]
        if len(gene_pan) > 0:
            top1_count = (gene_pan['percentile'] <= 1.0).sum()
            r['pan_top1_count'] = top1_count
            r['pan_median_pct'] = gene_pan['percentile'].median()
            print(f"  泛癌 top1%: {top1_count}/33 癌种  中位排名: {r['pan_median_pct']:.2f}%")
        else:
            print(f"  泛癌数据未找到 {gene}")
            r['pan_top1_count'] = None

    # 4c. 生存分析
    if ens in df.index:
        expr_s = df.loc[ens, :].astype(float)
        # 匹配临床数据
        common = expr_s.index.intersection(clin.index)
        if len(common) > 50:
            expr_c = expr_s[common]
            clin_c = clin.loc[common]
            # 找生存列
            os_col  = None
            osc_col = None
            for col in clin_c.columns:
                if 'overall_survival' in col.lower() or col == 'OS':
                    os_col = col
                if 'vital_status' in col.lower() or col in ['OS.time','DSS.time']:
                    osc_col = col

            # 尝试常见列名
            for os_try in ['OS','overall_survival','days_to_death']:
                if os_try in clin_c.columns:
                    os_col = os_try
                    break
            for osc_try in ['OS.time','days_to_last_followup','vital_status']:
                if osc_try in clin_c.columns:
                    osc_col = osc_try
                    break

            if os_col and osc_col:
                df_km = pd.DataFrame({
                    'expr': expr_c,
                    'time': pd.to_numeric(clin_c[osc_col], errors='coerce'),
                    'event': pd.to_numeric(clin_c[os_col], errors='coerce')
                }).dropna()
                if len(df_km) > 30:
                    cutoff = df_km['expr'].quantile(0.75)
                    df_km['group'] = (df_km['expr'] >= cutoff).astype(int)
                    try:
                        from lifelines.statistics import logrank_test
                        high = df_km[df_km['group']==1]
                        low  = df_km[df_km['group']==0]
                        lr   = logrank_test(high['time'], low['time'],
                                           high['event'], low['event'])
                        r['km_p'] = lr.p_value
                        print(f"  KM log-rank p={lr.p_value:.4f}")
                    except Exception as e:
                        print(f"  KM失败: {e}")
                        r['km_p'] = None
            else:
                print(f"  生存列未找到: {list(clin_c.columns[:5])}")
                r['km_p'] = None

    # 4d. 免疫相关性
    if ens in df.index:
        expr_t = df.loc[ens].astype(float)
        immune_rs = {}
        for igens, igene in IMMUNE_GENES.items():
            if igens in df.index:
                iexpr = df.loc[igens].astype(float)
                common = expr_t.index.intersection(iexpr.index)
                if len(common) > 30:
                    rv, pv = stats.spearmanr(expr_t[common], iexpr[common])
                    immune_rs[igene] = {'r': rv, 'p': pv}
        r['immune'] = immune_rs
        for ig, iv in immune_rs.items():
            print(f"  {ig}: r={iv['r']:.3f} p={iv['p']:.4f}")

    # 4e. 外部队列排名
    for cohort_name, cohort_df in [('GEO', geo), ('ACRG', acrg)]:
        if gene in cohort_df.index:
            cohort_vars = cohort_df.var(axis=1)
            gene_var_c  = float(cohort_vars[gene])
            rank_c = int((cohort_vars > gene_var_c).sum()) + 1
            pct_c  = rank_c / len(cohort_vars) * 100
            r[f'{cohort_name}_pct'] = pct_c
            print(f"  {cohort_name} rank: top {pct_c:.2f}%")
        else:
            r[f'{cohort_name}_pct'] = None
            print(f"  {cohort_name}: {gene} 未找到")

    results[gene] = r

# ── 5. 图：4基因×4分析 summary panel ──────────────────────
print("\n生成图...")

fig = plt.figure(figsize=(18, 12))
gs  = gridspec.GridSpec(3, 4, figure=fig, wspace=0.4, hspace=0.5)

genes = list(MODE3_GENES.values())
colors = ['#d62728','#ff7f0e','#2ca02c','#9467bd']

# Row 1：TANK percentile rank（三队列）
ax_rank = [fig.add_subplot(gs[0, i]) for i in range(4)]
for i, (gene, col) in enumerate(zip(genes, colors)):
    ax = ax_rank[i]
    r  = results[gene]
    cohorts = ['TCGA-STAD', 'GEO', 'ACRG']
    pcts    = [
        r.get('stad_pct', None),
        r.get('GEO_pct', None),
        r.get('ACRG_pct', None)
    ]
    valid_c = [c for c,p in zip(cohorts,pcts) if p is not None]
    valid_p = [p for p in pcts if p is not None]
    bars = ax.bar(valid_c, valid_p, color=col, alpha=0.85)
    ax.axhline(1, color='red', linestyle='--', linewidth=1.5, alpha=0.8)
    for bar, pct in zip(bars, valid_p):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05,
                f'{pct:.2f}%', ha='center', fontsize=8, fontweight='bold')
    ax.set_title(f'{gene}\nTANK Rank (3 cohorts)', fontweight='bold', fontsize=9)
    ax.set_ylabel('Percentile (lower=better)', fontsize=8)
    ax.set_ylim(0, max(valid_p)*1.3 if valid_p else 5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

# Row 2：免疫相关性
ax_imm = [fig.add_subplot(gs[1, i]) for i in range(4)]
for i, (gene, col) in enumerate(zip(genes, colors)):
    ax  = ax_imm[i]
    r   = results[gene]
    imm = r.get('immune', {})
    if imm:
        ig_names = list(imm.keys())
        ig_rs    = [imm[g]['r'] for g in ig_names]
        ig_ps    = [imm[g]['p'] for g in ig_names]
        bar_cols = ['#d62728' if p < 0.05 else '#aec7e8' for p in ig_ps]
        ax.barh(ig_names, ig_rs, color=bar_cols, alpha=0.85)
        ax.axvline(0, color='black', linewidth=0.8)
        ax.axvline(0.3,  color='gray', linestyle=':', linewidth=1, alpha=0.6)
        ax.axvline(-0.3, color='gray', linestyle=':', linewidth=1, alpha=0.6)
    ax.set_title(f'{gene}\nImmune Correlation', fontweight='bold', fontsize=9)
    ax.set_xlabel('Spearman r', fontsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

# Row 3：KM生存曲线
ax_km = [fig.add_subplot(gs[2, i]) for i in range(4)]
for i, (ens, gene) in enumerate(MODE3_GENES.items()):
    ax  = ax_km[i]
    col = colors[i]
    r   = results[gene]
    p   = r.get('km_p', None)

    if ens in df.index:
        expr_s = df.loc[ens].astype(float)
        common = expr_s.index.intersection(clin.index)
        if len(common) > 50:
            expr_c = expr_s[common]
            clin_c = clin.loc[common]

            # 找生存列
            os_col = osc_col = None
            for os_try in ['OS','overall_survival']:
                if os_try in clin_c.columns:
                    os_col = os_try; break
            for osc_try in ['OS.time','days_to_last_followup']:
                if osc_try in clin_c.columns:
                    osc_col = osc_try; break

            if os_col and osc_col:
                df_km = pd.DataFrame({
                    'expr':  expr_c,
                    'time':  pd.to_numeric(clin_c[osc_col], errors='coerce'),
                    'event': pd.to_numeric(clin_c[os_col],  errors='coerce')
                }).dropna()

                if len(df_km) > 30:
                    cutoff = df_km['expr'].quantile(0.75)
                    high = df_km[df_km['expr'] >= cutoff]
                    low  = df_km[df_km['expr'] <  cutoff]

                    kmf = KaplanMeierFitter()
                    kmf.fit(high['time'], high['event'], label=f'High (n={len(high)})')
                    kmf.plot_survival_function(ax=ax, color=col, ci_show=False)
                    kmf.fit(low['time'],  low['event'],  label=f'Low (n={len(low)})')
                    kmf.plot_survival_function(ax=ax, color='gray', ci_show=False,
                                               linestyle='--')
                    p_str = f"p={p:.4f}" if p and p >= 0.0001 else "p<0.0001" if p else "N/A"
                    ax.set_title(f'{gene}\nKM Survival ({p_str})',
                                fontweight='bold', fontsize=9)
                    ax.set_xlabel('Time', fontsize=8)
                    ax.set_ylabel('Survival Probability', fontsize=8)
                    ax.legend(fontsize=7)
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                    continue

    ax.text(0.5, 0.5, 'Insufficient data', ha='center', va='center',
            transform=ax.transAxes, fontsize=9, color='gray')
    ax.set_title(f'{gene}\nKM Survival', fontweight='bold', fontsize=9)

plt.suptitle('Mode 3 Therapeutic Antigen Candidates: Multi-dimensional Validation\n'
             '(MSLN, OLFM4, VSIG1, MUC16 — Tumor-enriched Heterogeneous Expression)',
             fontsize=12, fontweight='bold', y=1.01)

plt.savefig(OUTPUT_PNG, dpi=150, bbox_inches='tight')
plt.close()

# 保存文字结果
with open(OUTPUT_TXT, 'w', encoding='utf-8') as f:
    f.write("=== Mode 3 Gene Validation Results ===\n\n")
    for gene, r in results.items():
        f.write(f"--- {gene} ---\n")
        f.write(f"STAD TANK rank: top {r.get('stad_pct','N/A'):.2f}%\n")
        f.write(f"GEO rank: top {r.get('GEO_pct','N/A')}\n")
        f.write(f"ACRG rank: top {r.get('ACRG_pct','N/A')}\n")
        f.write(f"KM p: {r.get('km_p','N/A')}\n")
        if 'immune' in r:
            for ig, iv in r['immune'].items():
                f.write(f"  {ig}: r={iv['r']:.3f} p={iv['p']:.4f}\n")
        f.write("\n")

print(f"\n图: {OUTPUT_PNG}")
print(f"结果: {OUTPUT_TXT}")
print("✅ 完成")