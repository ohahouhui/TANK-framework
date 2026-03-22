import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import urllib.request
import os
import time

# 33个TCGA癌种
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

# 关键靶点
targets = {
    "CLDN18.2": "ENSG00000066405",
    "HER2":     "ENSG00000141736",
    "MSLN":     "ENSG00000102854",
    "MUC16":    "ENSG00000181143",
    "MUC2":     "ENSG00000198788",
    "VSIG1":    "ENSG00000101842",
    "EGFR":     "ENSG00000146648",
    "PRAME":    "ENSG00000185686",
}

# 噪音基因
noise_genes = [
    "ENSG00000182333", "ENSG00000229807",
    "ENSG00000129824", "ENSG00000012817",
    "ENSG00000221867", "ENSG00000229859",
]

def is_noise(gene_id):
    for n in noise_genes:
        if n in str(gene_id):
            return True
    return False

results = []
failed = []

for cancer, url in datasets.items():
    filename = f"TCGA-{cancer}.star_counts.tsv.gz"
    
    try:
        # 下载
        if not os.path.exists(filename):
            print(f"[下载] {cancer}...")
            urllib.request.urlretrieve(url, filename)
            print(f"[OK] {cancer} 下载完成")
        else:
            print(f"[跳过] {cancer} 已存在")
        
        # 加载
        df = pd.read_csv(filename, sep="\t", index_col=0, compression="gzip")
        n_samples = df.shape[1]
        
        # 过滤噪音
        mask = ~df.index.map(is_noise)
        df_clean = df[mask]
        
        # 方差排序
        variance = df_clean.var(axis=1)
        ranked = variance.sort_values(ascending=False).reset_index()
        ranked.columns = ["gene_id", "variance"]
        ranked["rank"] = ranked.index + 1
        ranked["percentile"] = ranked["rank"] / len(ranked) * 100
        
        # 查找靶点
        for gene_name, eid in targets.items():
            row = ranked[ranked["gene_id"].str.contains(eid)]
            if len(row) > 0:
                r = row.iloc[0]
                results.append({
                    "cancer": cancer,
                    "n_samples": n_samples,
                    "gene": gene_name,
                    "rank": int(r["rank"]),
                    "total": len(ranked),
                    "percentile": round(r["percentile"], 3),
                    "variance": round(r["variance"], 4),
                    "top1pct": "YES" if r["percentile"] < 1.0 else "no"
                })
        
        print(f"[完成] {cancer} (n={n_samples})")
        
    except Exception as e:
        print(f"[错误] {cancer}: {e}")
        failed.append(cancer)
    
    time.sleep(1)

# 保存结果
df_results = pd.DataFrame(results)
df_results.to_csv("TANK_pan33_results.csv", index=False)

# 打印汇总
print("\n\n=== 全癌种TANK分析完成 ===")
print(f"成功: {33-len(failed)} 个癌种")
if failed:
    print(f"失败: {failed}")

print("\n=== Top 1% 命中汇总 ===")
top_hits = df_results[df_results["top1pct"]=="YES"]
print(top_hits[["cancer","gene","rank","percentile","n_samples"]].sort_values(["gene","percentile"]).to_string())

print("\n[OK] 完整结果保存到 TANK_pan33_results.csv")
