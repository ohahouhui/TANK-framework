"""
TANK Pan-Cancer Full Genome Mining Engine
========================================
第三篇底座脚本：全基因组 × 33癌种方差扫描
输出：
  1. TANK_pan33_top1pct_matrix.csv  — 基因 × 癌种 百分位矩阵（只含≥1个癌种top1%的基因）
  2. TANK_pan33_pancancer_hits.csv  — 在≥N个癌种同时进top1%的基因汇总
  3. TANK_pan33_per_cancer/         — 每个癌种的完整top1%基因列表（备用）

运行前提：
  - 33个 TCGA-[癌种].star_counts.tsv.gz 已存在于脚本同目录（或会自动下载）
  - pip install pandas numpy tqdm

作者：Xiaoqi (Simon) Hu，2026
"""

import pandas as pd
import numpy as np
import os
import time
import urllib.request
from pathlib import Path

# ─── 配置 ───────────────────────────────────────────────────────────────────

# 进top1%的癌种数阈值（调这个数字控制候选池大小）
MIN_CANCER_COUNT = 3   # 在≥3个癌种top1% → 约200-600个候选基因

# 是否保存每个癌种的完整top1%列表（磁盘空间 ~几MB，建议True）
SAVE_PER_CANCER = True

# 数据目录（默认当前目录）
DATA_DIR = Path(".")
OUTPUT_DIR = Path(".")
PER_CANCER_DIR = OUTPUT_DIR / "TANK_pan33_per_cancer"

# ─── 数据集 ─────────────────────────────────────────────────────────────────

datasets = {
    "ACC":  "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-ACC.star_counts.tsv.gz",
    "BLCA": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-BLCA.star_counts.tsv.gz",
    "BRCA": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-BRCA.star_counts.tsv.gz",
    "CESC": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-CESC.star_counts.tsv.gz",
    "CHOL": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-CHOL.star_counts.tsv.gz",
    "COAD": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-COAD.star_counts.tsv.gz",
    "DLBC": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-DLBC.star_counts.tsv.gz",
    "ESCA": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-ESCA.star_counts.tsv.gz",
    "GBM":  "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-GBM.star_counts.tsv.gz",
    "HNSC": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-HNSC.star_counts.tsv.gz",
    "KICH": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-KICH.star_counts.tsv.gz",
    "KIRC": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-KIRC.star_counts.tsv.gz",
    "KIRP": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-KIRP.star_counts.tsv.gz",
    "LAML": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-LAML.star_counts.tsv.gz",
    "LGG":  "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-LGG.star_counts.tsv.gz",
    "LIHC": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-LIHC.star_counts.tsv.gz",
    "LUAD": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-LUAD.star_counts.tsv.gz",
    "LUSC": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-LUSC.star_counts.tsv.gz",
    "MESO": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-MESO.star_counts.tsv.gz",
    "OV":   "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-OV.star_counts.tsv.gz",
    "PAAD": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-PAAD.star_counts.tsv.gz",
    "PCPG": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-PCPG.star_counts.tsv.gz",
    "PRAD": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-PRAD.star_counts.tsv.gz",
    "READ": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-READ.star_counts.tsv.gz",
    "SARC": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-SARC.star_counts.tsv.gz",
    "SKCM": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-SKCM.star_counts.tsv.gz",
    "STAD": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-STAD.star_counts.tsv.gz",
    "TGCT": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-TGCT.star_counts.tsv.gz",
    "THCA": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-THCA.star_counts.tsv.gz",
    "THYM": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-THYM.star_counts.tsv.gz",
    "UCEC": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-UCEC.star_counts.tsv.gz",
    "UCS":  "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-UCS.star_counts.tsv.gz",
    "UVM":  "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-UVM.star_counts.tsv.gz",
}

# 过滤掉的噪音基因（性别相关/假基因）
NOISE_GENES = {
    "ENSG00000182333", "ENSG00000229807",
    "ENSG00000129824", "ENSG00000012817",
    "ENSG00000221867", "ENSG00000229859",
}

# 已知靶点（用于验证：跑完后确认它们在结果里）
KNOWN_TARGETS = {
    "CLDN18.2": "ENSG00000066405",
    "HER2":     "ENSG00000141736",
    "MSLN":     "ENSG00000102854",
    "MUC16":    "ENSG00000181143",
    "VSIG1":    "ENSG00000101842",
    "EGFR":     "ENSG00000146648",
    "PRAME":    "ENSG00000185686",
    "CLDN6":    "ENSG00000184697",   # 新靶点验证
}

# ─── 主逻辑 ──────────────────────────────────────────────────────────────────

def strip_version(eid: str) -> str:
    """ENSG00000066405.15 → ENSG00000066405"""
    return eid.split(".")[0]

def is_noise(gene_id: str) -> bool:
    base = strip_version(str(gene_id))
    return base in NOISE_GENES

def process_cancer(cancer: str, url: str) -> pd.DataFrame | None:
    """
    处理单个癌种，返回 top1% 基因的 DataFrame：
    columns: [gene_id_base, percentile, rank, total, n_samples]
    """
    filename = DATA_DIR / f"TCGA-{cancer}.star_counts.tsv.gz"

    # 下载（若不存在）
    if not filename.exists():
        print(f"  [下载] {cancer}...")
        try:
            urllib.request.urlretrieve(url, filename)
        except Exception as e:
            print(f"  [错误] 下载失败 {cancer}: {e}")
            return None

    # 读取
    try:
        df = pd.read_csv(filename, sep="\t", index_col=0, compression="gzip")
    except Exception as e:
        print(f"  [错误] 读取失败 {cancer}: {e}")
        return None

    n_samples = df.shape[1]
    if n_samples < 10:
        print(f"  [跳过] {cancer} 样本数太少 (n={n_samples})")
        return None

    # 过滤噪音
    mask = ~pd.Index([is_noise(g) for g in df.index])
    df_clean = df.loc[mask]

    # 全基因组方差计算（向量化，快）
    variance = df_clean.var(axis=1)
    total = len(variance)

    # 排名
    ranked = variance.rank(ascending=False, method="min").astype(int)

    # 只保留top 1%
    top1_mask = ranked <= int(total * 0.01)
    top1_genes = ranked[top1_mask].reset_index()
    top1_genes.columns = ["gene_id_raw", "rank"]
    top1_genes["gene_id_base"] = top1_genes["gene_id_raw"].apply(strip_version)
    top1_genes["percentile"] = (top1_genes["rank"] / total * 100).round(4)
    top1_genes["total"] = total
    top1_genes["n_samples"] = n_samples
    top1_genes["cancer"] = cancer

    print(f"  [完成] {cancer}: n={n_samples}, 基因数={total}, top1%={len(top1_genes)}")
    return top1_genes[["cancer", "gene_id_base", "rank", "percentile", "total", "n_samples"]]


# ─── 运行 ────────────────────────────────────────────────────────────────────

if SAVE_PER_CANCER:
    PER_CANCER_DIR.mkdir(exist_ok=True)

all_results = []
failed = []

print("=" * 60)
print("TANK Pan-Cancer Full Genome Scan")
print(f"目标：{len(datasets)} 个癌种，全基因组方差排名")
print("=" * 60)

for i, (cancer, url) in enumerate(datasets.items(), 1):
    print(f"\n[{i:02d}/{len(datasets)}] 处理 {cancer}...")
    result = process_cancer(cancer, url)

    if result is not None:
        all_results.append(result)
        if SAVE_PER_CANCER:
            result.to_csv(PER_CANCER_DIR / f"{cancer}_top1pct.csv", index=False)
    else:
        failed.append(cancer)

    time.sleep(0.5)  # 礼貌性延迟

# ─── 汇总 ────────────────────────────────────────────────────────────────────

print("\n\n" + "=" * 60)
print("汇总阶段")
print("=" * 60)

if not all_results:
    print("[错误] 没有成功处理任何癌种")
    exit(1)

combined = pd.concat(all_results, ignore_index=True)

# 构建百分位矩阵：行=基因，列=癌种
print("\n构建基因×癌种百分位矩阵...")
matrix = combined.pivot_table(
    index="gene_id_base",
    columns="cancer",
    values="percentile",
    aggfunc="min"   # 若有重复取最低（最好）百分位
)

# 每个基因进入top1%的癌种数
matrix["n_cancers_top1pct"] = matrix.notna().sum(axis=1)

# 过滤：至少在MIN_CANCER_COUNT个癌种里进top1%
hits = matrix[matrix["n_cancers_top1pct"] >= MIN_CANCER_COUNT].copy()
hits = hits.sort_values("n_cancers_top1pct", ascending=False)

print(f"  总基因数（至少1癌种top1%）：{len(matrix)}")
print(f"  ≥{MIN_CANCER_COUNT}个癌种top1%：{len(hits)}")

# 保存
matrix.reset_index().to_csv(OUTPUT_DIR / "TANK_pan33_top1pct_matrix.csv", index=False)
hits.reset_index().to_csv(OUTPUT_DIR / "TANK_pan33_pancancer_hits.csv", index=False)
print(f"\n  已保存：TANK_pan33_top1pct_matrix.csv")
print(f"  已保存：TANK_pan33_pancancer_hits.csv")

# ─── 验证：已知靶点 ──────────────────────────────────────────────────────────

print("\n\n=== 已知靶点验证 ===")
print(f"{'靶点':<12} {'Ensembl ID':<20} {'命中癌种数':<12} {'最低百分位(癌种)'}")
print("-" * 65)

for name, eid in KNOWN_TARGETS.items():
    if eid in matrix.index:
        row = matrix.loc[eid]
        n = int(row["n_cancers_top1pct"])
        # 找最低百分位的癌种
        cancer_cols = [c for c in matrix.columns if c != "n_cancers_top1pct"]
        best = row[cancer_cols].dropna()
        if len(best) > 0:
            best_cancer = best.idxmin()
            best_pct = best.min()
            print(f"{name:<12} {eid:<20} {n:<12} {best_pct:.3f}% ({best_cancer})")
        else:
            print(f"{name:<12} {eid:<20} 未进入任何癌种top1%")
    else:
        print(f"{name:<12} {eid:<20} 未找到（检查Ensembl ID）")

# ─── 快速预览：泛癌top候选 ──────────────────────────────────────────────────

print(f"\n\n=== Top 20 泛癌候选（按命中癌种数排序）===")
preview_cols = ["gene_id_base", "n_cancers_top1pct"]
print(hits.reset_index()[preview_cols].head(20).to_string(index=False))

# ─── 完成 ────────────────────────────────────────────────────────────────────

print("\n\n" + "=" * 60)
print("扫描完成")
print(f"  成功癌种：{len(datasets) - len(failed)}/33")
if failed:
    print(f"  失败癌种：{failed}")
print(f"\n下一步：")
print(f"  1. 打开 TANK_pan33_pancancer_hits.csv")
print(f"  2. 用 tank_filter_candidates.py 做四层漏斗筛选")
print(f"     （高variance + GTEx安全 + DepMap依赖 + 临床管线空白）")
print("=" * 60)
