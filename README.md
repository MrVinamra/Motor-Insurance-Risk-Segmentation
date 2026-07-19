# Insurance Risk Clustering + Poisson Pricing

Segmented 100K French auto insurance policies into 6 behavioral risk clusters using KMeans + PCA, then fitted per-cluster Poisson GLM to derive risk multipliers and quantify adverse selection under flat-rate pricing.

---

## Business Problem

Motor insurers using flat-rate pricing face adverse selection: safe drivers overpay and leave for cheaper competitors, while risky drivers underpay and stay. Over time, the insurer retains an increasingly risky pool, eroding profitability.

This project builds a data-driven segmentation + pricing framework that:
- Discovers latent risk segments from policy characteristics
- Estimates claim frequency separately per segment
- Quantifies how much flat-rate pricing over/undercharges each segment

---

## Dataset

**French Motor Third-Party Liability — freMTPL2freq**
- Source: [Kaggle](https://www.kaggle.com/datasets/floser/french-motor-claims-datasets-fremtpl2freq)
- Raw size: ~678K policies
- Sample used: 100K (stratified on ClaimNb to preserve rare claim events)

**Key features:**
| Feature | Description |
|---|---|
| ClaimNb | Number of claims filed (target) |
| Exposure | Fraction of year policy was active |
| BonusMalus | French no-claims discount score |
| DrivAge | Driver age |
| VehPower / VehAge | Vehicle power and age |
| Density | Population density of area |
| Area / Region | Geographic identifiers |
| VehBrand / VehGas | Vehicle characteristics |

---

## Methodology

### Pipeline Overview
```
Raw 678K policies
    → Stratified 100K sample (Phase 1)
    → Feature engineering: 35 clustering features + raw regression features (Phase 2)
    → PCA: 14 components, 90.35% variance (Phase 3)
    → KMeans K=6 [winner] | DBSCAN [eliminated] | Hierarchical [eliminated] (Phase 3)
    → Validation: Silhouette + DB + CH + Bootstrap ARI (Phase 4)
    → Per-cluster Poisson GLM + risk multipliers (Phase 5)
    → Adverse selection quantification + archetype profiles (Phase 6)
```

### Clustering

Three methods benchmarked on identical 30K PCA-reduced subset:

| Method | Result | Reason |
|---|---|---|
| KMeans | **Winner — K=6** | Best silhouette, DB, CH; ARI=0.97 stability |
| DBSCAN | Eliminated | 1 cluster (96.3%) + 3.7% noise — data has no density structure |
| Hierarchical | Eliminated | Lower metrics than KMeans on all three criteria |

### PCA
- Input: 35 features (5 z-scored numericals + 30 one-hot categoricals)
- Output: 14 components at 90.35% cumulative variance
- PC1: BonusMalus + DrivAge (risk-age axis)
- PC2: Density + VehAge (urban-vehicle axis)
- PC3: VehPower (engine power axis)

### Poisson Pricing
- Global baseline GLM on 100K policies with log(Exposure) offset
- Per-cluster GLM fitted separately inside each K=6 segment
- Risk multiplier = cluster predicted rate / population average rate
- Pure premium = predicted claim frequency × €1,500 assumed severity

---

## Results

### Cluster Archetypes

| Cluster | Archetype | Size | Risk Mult | Fair Premium | vs Flat Rate |
|---|---|---|---|---|---|
| 5 | Young Risky Urban | 18,508 | 1.51x | €248 | +50% underpriced |
| 0 | Urban New-Car Driver | 17,280 | 1.45x | €238 | +45% underpriced |
| 2 | Average Urban Driver | 10,361 | 1.01x | €166 | correctly priced |
| 3 | Dense Urban Old-Car Driver | 18,495 | 0.82x | €135 | -18% overpriced |
| 1 | Experienced Rural Driver | 13,213 | 0.74x | €122 | -26% overpriced |
| 4 | Rural Safe Long-Term | 22,143 | 0.63x | €104 | -37% overpriced |

Flat rate baseline: €164.60

### Adverse Selection Scenario
If 50% of Cluster 4 (Rural Safe) exits due to overpricing:
- Loss ratio deteriorates by ~2.4 percentage points
- Revenue lost from safe drivers not offset by lower claims
- Remaining pool skews toward higher-risk segments

### Key Model Findings
- BonusMalus dominates: coefficient 1.677, exp(coef)=5.35x — confirms French actuarial design
- Risk multiplier spread: 0.63x–1.51x (2.38x highest/lowest)
- Bootstrap stability: ARI=0.97 across 3 runs — highly reproducible clusters
- Overdispersion: Pearson chi²/df = 2.01 — documented limitation

---

## Repository Structure

```
insurance_clustering/
├── notebooks/
│   ├── 01_data_prep.ipynb          # Download, clean, stratified sample
│   ├── 02_features.ipynb           # Feature engineering (clustering + regression)
│   ├── 03_Clustering.ipynb         # PCA + KMeans + DBSCAN + Hierarchical
│   ├── 04_validation.ipynb         # Method selection + stability
│   ├── 05_poisson_pricing.ipynb    # Poisson GLM + risk multipliers
│   └── 06_analysis.ipynb           # Business analysis + visualizations
├── data/
│   ├── raw/                        # freMTPL2freq.csv (download separately)
│   ├── clean/                      # policies_clean.parquet
│   ├── features/                   # clustering_features.parquet, regression_features.parquet
│   ├── reduced/                    # X_pca.npy
│   ├── clusters/                   # label files + final_labels.parquet
│   ├── pricing/                    # risk profiles + premium recommendations
│   └── analysis/                   # cluster table + scenario analysis
├── plots/                          # All visualizations
├── requirements.txt
├── CLAUDE.md                       # Full project specification + decisions log
└── README.md
```

---

## Setup

```bash
git clone https://github.com/MrVinamra/insurance-risk-clustering
cd insurance-risk-clustering
pip install -r requirements.txt
```

Download dataset from [Kaggle](https://www.kaggle.com/datasets/floser/french-motor-claims-datasets-fremtpl2freq) and place `freMTPL2freq.csv` in `data/raw/`.

Run notebooks in order: 01 → 02 → 03 → 04 → 05 → 06.

**Note:** Phase 3 (03_Clustering.ipynb) requires ~4GB free RAM for hierarchical clustering. Run on Google Colab if local RAM is insufficient.

---

## Known Limitations

- Clusters are primarily demographic-geographic rather than purely behavioral — BonusMalus separates only the highest-risk cluster (C5)
- Poisson overdispersion (dispersion=2.01) — standard errors underestimated; Negative Binomial would be more appropriate
- €1,500 severity is an assumption — freMTPL2sev provides real severity data for extension
- Cluster 3 Poisson model did not fully converge (IRLS accepted) — predictions approximate
- Hierarchical clustering limited to 30K subsample — not scalable to full 100K

---

## Tech Stack

Python 3.11 · scikit-learn 1.4 · statsmodels 0.14 · pandas 2.2 · numpy 1.26 · scipy 1.12 · seaborn 0.13 · matplotlib 3.8 · pyarrow 15.0

---

## CV Bullets

**Segmented 100K French auto policies into 6 risk clusters via KMeans+PCA; benchmarked DBSCAN and hierarchical; selected K=6 on ARI=0.97**

**Fitted per-cluster Poisson GLM; risk multipliers 0.63x–1.51x; flat rate underprices riskiest cluster by 50%**
