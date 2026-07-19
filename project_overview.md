# Project Overview — Insurance Risk Segmentation & Poisson Pricing

**Author:** Vinamra Choudhary | PGDBA Batch 11, IIM Calcutta / IIT Kharagpur / ISI Kolkata

---

## What This Project Does

Traditional motor insurance pricing uses a single Poisson GLM on the full policyholder population, with predefined rating factors (age, region, vehicle type). This approach has a structural flaw: it treats all policies within a demographic bucket identically, ignoring hidden risk subgroups.

This project addresses that flaw by:

1. Discovering latent risk segments in 100K French auto insurance policies using unsupervised clustering
2. Fitting a separate Poisson GLM inside each segment — so coefficients reflect that segment's specific claim behavior, not a population average
3. Quantifying how much a flat-rate insurer over/undercharges each segment, creating a concrete adverse selection scenario

---

## The Business Problem

Under flat-rate pricing, the insurer charges everyone in a demographic group the same premium. The consequence:

- Safe drivers overpay → they leave for cheaper competitors
- Risky drivers underpay → they stay because they're getting a discount
- Over time, the insurer's remaining pool becomes riskier → loss ratio rises → profitability falls

This is adverse selection. It's not a theoretical risk — it's the primary reason for underwriting losses in commodity insurance markets.

This project puts numbers on it:
- The riskiest segment (Cluster 5 — young urban drivers) is undercharged by 50% under flat rate
- The safest segment (Cluster 4 — rural long-term drivers) is overcharged by 37%
- If 50% of Cluster 4 exits, loss ratio deteriorates by ~2.4 percentage points

---

## Data

**freMTPL2freq** — French Motor Third-Party Liability Insurance dataset. 678K policies with claim counts and policy characteristics. Publicly available on Kaggle.

Working sample: 100K policies stratified by claim count to preserve rare high-claim events.

---

## Technical Approach

### Feature Engineering
Two separate feature sets from the same source data:

**Clustering features (35 columns):**
- 5 numerical features with log-transforms + z-scoring (BonusMalus, Density, VehAge, DrivAge, VehPower)
- 30 one-hot encoded categorical features (Area, VehGas, VehBrand, Region top-10)

**Regression features (raw):**
- Same variables kept at original scale — GLM interprets coefficients on original units
- Categoricals as category dtype for statsmodels formula interface

### Dimensionality Reduction
PCA reduced 35 mixed-type features to 14 principal components (90.35% variance retained). PCA was necessary because:
- Distance metrics break down in 35 dimensions (curse of dimensionality)
- 30 binary one-hot columns distort Euclidean distance calculations
- PCA produces continuous, dense components suitable for KMeans and DBSCAN

PC1 (dominant): BonusMalus + DrivAge — the risk-age axis. The fact that PCA naturally extracted the two most actuarially relevant variables as the first principal component validates the feature engineering.

### Clustering Method Selection

Three methods benchmarked. All evaluated on the same 30K policy subset for fair comparison.

**KMeans (winner — K=6):**
- Silhouette: 0.124 | Davies-Bouldin: 1.848 | Calinski-Harabasz: 3,880
- Bootstrap ARI: 0.968 — highly stable clusters across 3 resamplings
- All clusters 10.3%–22.1% of population — well-balanced

**DBSCAN (eliminated):**
- k-distance plot (k=100) showed no elbow — data has uniform density in PCA space
- Result at eps=1.38, min_samples=100: 1 cluster (96.3%) + 3.7% noise
- Insurance risk profiles exist on a continuum; there are no dense islands to detect

**Hierarchical/Ward (eliminated):**
- Lower silhouette, DB, and CH than KMeans at every K value tested
- Limited to 30K subsample due to O(n²) memory complexity
- Would reduce CV coverage from 100K to 30K policies — material disadvantage

### Poisson Pricing Layer

**Global baseline model:**
```
log(E[ClaimNb]) = log(Exposure) + β₀ + β₁·VehPower + β₂·log(1+VehAge) 
                + β₃·DrivAge + β₄·log(BonusMalus) + β₅·log(1+Density)
                + C(Area) + C(VehGas) + C(VehBrand) + C(Region)
```

Key findings from baseline:
- BonusMalus coefficient: 1.677 → exp(1.677) = 5.35x — dominant predictor
- VehAge coefficient: -0.354 → older vehicles = 30% fewer claims
- Area, Density: not significant (absorbed by Region)
- Confirmed overdispersion: Pearson chi²/df = 2.01

**Per-cluster models:**
Same formula, fitted separately within each of the 6 clusters. This allows every coefficient — not just the intercept — to vary by cluster. A 1-unit increase in BonusMalus may mean different things for young urban drivers vs experienced rural drivers.

5/6 cluster models fully converged. Cluster 3 encountered quasi-complete separation (Region R42: 70 policies, 0 claims) which was addressed by collapsing sparse categories.

**Risk multiplier:**
```
Risk Multiplier = Cluster predicted annual claim rate / Population average annual claim rate
```

This answers: how much riskier is this cluster compared to the average policy?

---

## Results

### Risk Multipliers and Premium Recommendations

| Cluster | Archetype | Size | Risk Mult | Fair Premium | Flat Rate | Gap |
|---|---|---|---|---|---|---|
| 5 | Young Risky Urban | 18,508 | 1.51x | €247.65 | €164.60 | +50% |
| 0 | Urban New-Car Driver | 17,280 | 1.45x | €238.05 | €164.60 | +45% |
| 2 | Average Urban Driver | 10,361 | 1.01x | €166.35 | €164.60 | +1% |
| 3 | Dense Urban Old-Car Driver | 18,495 | 0.82x | €135.45 | €164.60 | -18% |
| 1 | Experienced Rural Driver | 13,213 | 0.74x | €121.80 | €164.60 | -26% |
| 4 | Rural Safe Long-Term | 22,143 | 0.63x | €103.95 | €164.60 | -37% |

Assumed claim severity: €1,500 (industry average; freMTPL2sev provides actual severity for extension).

### What This Means for Pricing

The 2.38x spread between highest (1.51x) and lowest (0.63x) risk multiplier means the insurer's flat rate is simultaneously:
- A 50% subsidy for the riskiest drivers (Cluster 5)
- A 37% penalty for the safest drivers (Cluster 4)

Safe drivers have a strong financial incentive to shop for cheaper alternatives. Risky drivers have a strong incentive to stay. This self-selection progressively concentrates risk in the insurer's book.

---

## Why This Approach Over a Simple GLM

A reasonable alternative: add cluster as a dummy variable in a single global model.

The problem: cluster-as-dummy only shifts the intercept per cluster. It assumes all other coefficients (age effect, vehicle effect, region effect) are identical across clusters. That's almost certainly wrong — the relationship between driver age and claim risk may be completely different for young urban drivers vs experienced rural drivers.

Per-cluster models allow every coefficient to be cluster-specific. The pricing implications emerge from the full conditional distribution within each segment, not from a population-averaged relationship.

---

## Limitations

**Clustering:**
- Silhouette scores (0.11-0.15) are low — clusters have soft, overlapping boundaries. Insurance risk is a continuum, not discrete blobs. This is expected, not a failure.
- Clusters are primarily demographic-geographic. BonusMalus only separates Cluster 5 (high BonusMalus=87) from the rest (all 51-55). The "behavioral" claim in the project title is partially overstated.

**Poisson GLM:**
- Overdispersion (dispersion=2.01) violates the mean=variance assumption. Standard errors are underestimated by ~√2. Negative Binomial would be more appropriate.
- Cluster 3 model did not fully converge. IRLS solution accepted as approximate.
- €1,500 severity is an undocumented industry assumption, not derived from this dataset.

**Scale:**
- Full 678K not used — Hierarchical clustering's O(n²) memory complexity made it infeasible. 100K preserves all distributional properties for the project's analytic goals.

---

## Files Produced

| File | Description |
|---|---|
| `data/clean/policies_clean.parquet` | 100K clean sample |
| `data/features/clustering_features.parquet` | 35-column scaled feature matrix |
| `data/features/regression_features.parquet` | Raw features for GLM |
| `data/reduced/X_pca.npy` | 14-component PCA output |
| `data/clusters/final_labels.parquet` | K=6 cluster assignments, 100K policies |
| `data/pricing/cluster_risk_profiles.parquet` | Risk multipliers per cluster |
| `data/pricing/premium_recommendations.parquet` | Pure premium per cluster |
| `data/analysis/final_cluster_table.parquet` | Full archetype table |
| `data/analysis/adverse_selection_scenario.parquet` | Loss ratio scenario |
| `plots/pca_clusters.png` | 2D PCA scatter by cluster |
| `plots/risk_multipliers.png` | Risk multiplier bar chart |
| `plots/actual_vs_predicted.png` | Actual vs predicted frequency |

---

## Tech Stack

Python 3.11 · scikit-learn · statsmodels · pandas · numpy · scipy · matplotlib · seaborn · pyarrow

---

## Contact

GitHub: [MrVinamra](https://github.com/MrVinamra)
HuggingFace: [vinamravc](https://huggingface.co/vinamravc)
