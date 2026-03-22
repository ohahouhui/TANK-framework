# TANK Framework

**Variance-based transcriptomic heterogeneity decomposition for pan-cancer therapeutic target discovery**

*Xiaoqi (Simon) Hu · Independent Researcher · Lower Hutt, New Zealand*

---

## Overview

TANK (Transcriptomic ANtigen variance-based ranking by K-decomposition) is a computational framework that identifies therapeutically actionable targets by decomposing inter-patient transcriptomic heterogeneity, rather than relying on mean expression differences (DEG).

**Core finding:** TANK accesses a clinically supported discovery space systematically missed by mean-based approaches (OR=9.65, p=0.049), with three independent prospective convergences on FDA-validated or clinically active targets.

---

## Three Prospective Convergences

| # | TANK Nomination | Clinical Validation |
|---|----------------|-------------------|
| 1 | CLDN6 (variance top 0.22%) | BNT211 Phase 1/2 (Nature Medicine 2023) |
| 2 | SLC34A2 (top pan-cancer recurrence) | TUB-040 Phase 1/2 (NCT06303505) |
| 3 | MAGEA4 (HNSC+LUSC+OV) | Tecelra — FDA approved August 2024 |

---

## Repository Structure
```
core/          # Core ranking and filtering pipeline
pan33/         # Pan-cancer 33-type analysis
validation/    # Target validation scripts (final versions)
paper4/        # DEG vs TANK comparative analysis
utils/         # Diagnostic and visualization tools
deprecated/    # Superseded versions (retained for transparency)
```

---

## Associated Preprints

- **Paper 1** (Gastric cancer PoC): Research Square, submitted 2026-03-21
- **Paper 2** (Four-mode framework, 33 cancer types): Research Square, under review
- **Paper 4** (DEG vs TANK methodology): Research Square, submitted 2026-03-22

---

## License

MIT
