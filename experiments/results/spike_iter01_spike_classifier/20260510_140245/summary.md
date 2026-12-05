# Spike Iter 01 — Spike Classifier: LR vs XGBoost

**Date:** 2026-05-10T14:02:56.056467+00:00
**Results dir:** experiments/results/spike_iter01_spike_classifier/20260510_140245

## Configuration
- Model types: LogisticRegressionCV, XGBClassifier
- Rolling window: 2160 hours (90 days)
- Threshold quantile: 90%
- Folds: 10 walk-forward, spaced 38 days
- Valid folds (with spikes in test window): 8
- Features: ['residual_demand_da', 'wind_speed_100m_da', 'cloudcover_da', 'sin_hour', 'cos_hour', 'sin_doy', 'cos_doy', 'dow_sin', 'dow_cos', 'residual_demand_rolling7d_da']

## Aggregate Metrics

| Metric | LR | XGBoost |
|---|---|---|
| AUROC | 0.8384 ± 0.1426 | 0.9637 ± 0.0384 |
| Average Precision | 0.4609 ± 0.3204 | 0.7358 ± 0.2403 |
| Brier Score | 0.1573 | 0.1273 |
| Precision@Top-10% | 0.2917 | 0.4167 |

## Fold-Level Metrics

| Fold | Train | Spikes | θ (EUR/MWh) | AUROC_LR | AUROC_XGB | AP_LR | AP_XGB | Brier_LR | Brier_XGB | P@10%_LR | P@10%_XGB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 50,039 | 5/38 | 125.0 | 0.5818 | 0.8788 | 0.3903 | 0.4046 | 0.2983 | 0.2227 | 0.3333 | 0.0000 |
| 2 | 50,951 | 5/38 | 126.0 | 0.9394 | 0.9515 | 0.6867 | 0.7226 | 0.1585 | 0.1953 | 0.6667 | 0.6667 |
| 3 | 51,863 | 0/38 | 140.6 | nan | nan | nan | nan | nan | nan | nan | nan |
| 4 | 52,775 | 3/38 | 150.1 | 0.8095 | 0.9619 | 0.2219 | 0.8095 | 0.0669 | 0.0581 | 0.0000 | 0.6667 |
| 5 | 53,687 | 1/38 | 164.9 | 0.7838 | 1.0000 | 0.1111 | 1.0000 | 0.1992 | 0.0337 | 0.0000 | 0.3333 |
| 6 | 54,599 | 1/38 | 162.6 | 1.0000 | 0.9730 | 1.0000 | 0.5000 | 0.2118 | 0.1474 | 0.3333 | 0.3333 |
| 7 | 55,511 | 0/38 | 155.8 | nan | nan | nan | nan | nan | nan | nan | nan |
| 8 | 56,423 | 2/38 | 134.1 | 0.9861 | 1.0000 | 0.8333 | 1.0000 | 0.0496 | 0.0600 | 0.6667 | 0.6667 |
| 9 | 57,335 | 2/38 | 122.7 | 0.9306 | 0.9444 | 0.3667 | 0.4500 | 0.1807 | 0.1838 | 0.3333 | 0.3333 |
| 10 | 58,247 | 1/38 | 117.8 | 0.6757 | 1.0000 | 0.0769 | 1.0000 | 0.0935 | 0.1172 | 0.0000 | 0.3333 |

## Hard Stop Check
Hard stop NOT triggered — XGBoost AUROC >= 0.65. Spike signal is learnable.

## LR Feature Importances (|coef| / sum)
  - residual_demand_da: 0.3292
  - cos_doy: 0.1867
  - dow_sin: 0.1200
  - sin_doy: 0.1163
  - cos_hour: 0.0875
  - residual_demand_rolling7d_da: 0.0504
  - sin_hour: 0.0367
  - dow_cos: 0.0347
  - wind_speed_100m_da: 0.0237
  - cloudcover_da: 0.0148

## XGBoost Feature Importances (gain)
  - residual_demand_da: 0.3216
  - cos_hour: 0.1292
  - sin_hour: 0.1195
  - dow_cos: 0.1157
  - dow_sin: 0.1043
  - sin_doy: 0.0725
  - cos_doy: 0.0702
  - residual_demand_rolling7d_da: 0.0422
  - wind_speed_100m_da: 0.0141
  - cloudcover_da: 0.0107

## Plots Saved
  - plots/roc_curves_lr_vs_xgb.png
  - plots/precision_recall_curves.png
  - plots/calibration_reliability_diagram.png
  - plots/feature_importance_lr.png
  - plots/feature_importance_xgb.png
  - plots/spike_probability_time_series.png
  - plots/hourly_spike_probability_profile.png
  - plots/fold_level_metrics.png
