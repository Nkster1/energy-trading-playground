# Spike Follow-up: p95 Threshold Experiment

**Date:** 2026-05-10T14:40:54.523780+00:00
**Results dir:** experiments/results/spike_followup_p95_threshold/20260510_144026

## Configuration
- Threshold quantile: p95 (vs p90 baseline)
- N_SCENARIOS: 20, N_FOLDS: 10, HORIZON: 38
- Battery: 2.0 MWh / 1.0 MW, eff=0.8464 round-trip
- Perfect PnL: 3210.39 EUR (100% capture)
- Locked baseline: 85.76% (2764.56 EUR)
- Current best: 90.76%

## Key Metrics: p95 vs p90 Comparison

| Metric | p90 (iter 2/3) | p95 (this exp) | Change |
|---|---|---|---|
| Mean FPR | 21.0% | 15.8% | -5.2 pp |
| Mean Spike Coverage | 91.7% | 100.0% | +8.3 pp |

## Lambda Sensitivity Sweep (3 folds, p95)
| λ | Mean PnL (EUR) | Mean Capture |
|---|---|---|
| 0.0 | 159.44 | 4.97% |
| 0.05 | 176.93 | 5.51% |
| 0.1 | 176.93 | 5.51% |
| 0.2 | 176.93 | 5.51% |
| 0.3 | 176.93 | 5.51% |

**Best lambda from p95 sweep:** 0.05

## Per-Variant Results
| Variant | Total PnL (EUR) | Total Capture | Mean Capture | vs p90 CVaR best (44.11%) | vs p90 Stoch λ=0 (53.32%) |
|---|---|---|---|---|---|
| Stoch λ=0 | 1367.27 | 42.59% | 4.26% | -1.52% | -10.73% |
| CVaR λ=0.05 | 1424.77 | 44.38% | 4.44% | +0.27% | -8.94% |
| CVaR λ=0.1 | 1424.77 | 44.38% | 4.44% | +0.27% | -8.94% |
| CVaR λ=0.2 | 1424.77 | 44.38% | 4.44% | +0.27% | -8.94% |

**Best CVaR variant (p95):** CVaR λ=0.05 = 44.38%
**p90 CVaR best:**             44.11%
**p90 Stoch λ=0:**             53.32%
**Locked baseline:**            85.76%
**Current best:**               90.76%

CVaR p95 **IMPROVES** over p90 CVaR best: 44.38% vs 44.11% (+0.27 pp).
CVaR p95 does NOT beat p90 Stoch λ=0: 44.38% vs 53.32%.
Does NOT beat current best (90.76%).

## Fold-Level Results
| Fold | θ_p95 | n_spikes_p95 | FPR | Coverage | Stoch | CVaR0.05 | CVaR0.1 | CVaR0.2 | Perfect |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 140.1 | 1 | 0.278 | 1.000 | 45.51 | 106.73 | 106.73 | 106.73 | 150.90 |
| 2 | 142.0 | 3 | 0.307 | 1.000 | 179.24 | 158.30 | 158.30 | 158.30 | 86.17 |
| 3 | 159.9 | 0 | 0.216 | N/A | 241.01 | 219.29 | 219.29 | 219.29 | 95.16 |
| 4 | 184.5 | 0 | 0.038 | N/A | 72.51 | 186.52 | 186.52 | 186.52 | 127.31 |
| 5 | 192.2 | 0 | 0.050 | N/A | 115.28 | 243.24 | 243.24 | 243.24 | 22.76 |
| 6 | 179.9 | 0 | 0.087 | N/A | 56.80 | 178.40 | 178.40 | 178.40 | 110.92 |
| 7 | 170.7 | 0 | 0.058 | N/A | 210.59 | 68.26 | 68.26 | 68.26 | 238.04 |
| 8 | 149.0 | 0 | 0.079 | N/A | 210.85 | 8.08 | 8.08 | 8.08 | 284.02 |
| 9 | 136.8 | 0 | 0.259 | N/A | 62.23 | 161.66 | 161.66 | 161.66 | 88.52 |
| 10 | 130.1 | 0 | 0.205 | N/A | 173.24 | 94.30 | 94.30 | 94.30 | 220.66 |

## Plots Saved
  - plots/fpr_coverage_comparison_p90_vs_p95.png
  - plots/pnl_capture_comparison.png
  - plots/cumulative_pnl_all_variants.png
  - plots/lambda_sensitivity_p95.png
  - plots/dispatch_schedule_spike_fold.png
  - plots/spike_probability_profile_p95.png
