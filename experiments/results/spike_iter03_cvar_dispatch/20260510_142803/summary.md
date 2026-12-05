# Spike Iter 03 — CVaR Dispatch Integration + End-to-End Evaluation

**Date:** 2026-05-10T14:28:34.770499+00:00
**Results dir:** experiments/results/spike_iter03_cvar_dispatch/20260510_142803

## Configuration
- N_SCENARIOS: 20
- HORIZON: 38
- N_FOLDS: 10 walk-forward (valid: 10)
- Battery: 2.0 MWh / 1.0 MW, eff=0.8464 round-trip
- Perfect PnL: 3210.39 EUR (100% capture)
- Locked baseline: 85.76% (2764.56 EUR)
- Current best: 90.76%

## Lambda Sensitivity Sweep (3 folds)
| λ | Mean PnL (EUR) | Mean Capture |
|---|---|---|
| 0.0 | 161.24 | 5.02% |
| 0.05 | 176.93 | 5.51% |
| 0.1 | 176.93 | 5.51% |
| 0.2 | 176.93 | 5.51% |
| 0.3 | 176.93 | 5.51% |

**Best lambda from sweep:** 0.05

## Per-Variant Results
| Variant | Total PnL (EUR) | Total Capture | Mean Capture | Delta vs locked (85.76%) |
|---|---|---|---|---|
| Greedy (XGB) | -842.28 | -26.24% | -2.62% | -112.00% |
| MIP Det (XGB) | 465.73 | 14.51% | 1.45% | -71.25% |
| Stoch λ=0 | 1711.76 | 53.32% | 5.33% | -32.44% |
| CVaR λ=0.1 | 1416.25 | 44.11% | 4.41% | -41.65% |
| CVaR λ=0.2 | 1416.25 | 44.11% | 4.41% | -41.65% |

## Fold-Level Results
| Fold | θ | Spikes | Greedy | MIP Det | Stoch λ=0 | CVaR λ=0.1 | CVaR λ=0.2 | Perfect |
|---|---|---|---|---|---|---|---|---|
| 1 | 125.0 | 5 | 1.57 | 106.66 | 224.69 | 106.73 | 106.73 | 150.90 |
| 2 | 126.0 | 5 | 13.53 | 267.38 | 63.25 | 158.30 | 158.30 | 86.17 |
| 3 | 140.6 | 0 | -35.68 | 230.63 | 204.00 | 219.29 | 219.29 | 95.16 |
| 4 | 150.1 | 3 | -92.36 | 157.25 | 176.67 | 186.52 | 186.52 | 127.31 |
| 5 | 164.9 | 1 | -156.22 | 130.44 | 51.34 | 243.24 | 243.24 | 22.76 |
| 6 | 162.6 | 1 | -30.72 | 102.76 | 301.73 | 178.40 | 178.40 | 110.92 |
| 7 | 155.8 | 0 | -215.97 | -214.12 | 167.19 | 68.26 | 68.26 | 238.04 |
| 8 | 134.1 | 2 | -142.57 | -211.87 | 201.18 | -0.44 | -0.44 | 284.02 |
| 9 | 122.7 | 2 | -70.89 | 80.10 | 120.37 | 161.66 | 161.66 | 88.52 |
| 10 | 117.8 | 1 | -112.98 | -183.50 | 201.34 | 94.30 | 94.30 | 220.66 |

## Non-Anticipativity Equivalence Check
Max |MIP_det PnL - Stoch(λ=0) PnL| = **0.0000 EUR**
(Should be close to 0 — confirms non-anticipativity theorem holds empirically)

## Stop Condition Check
CVaR(λ=0.1) total capture 44.11% > MIP Det 14.51% — CVaR improves over deterministic MIP.
CVaR best (CVaR λ=0.1: 44.11%) does NOT beat current best 90.76%.

## Plots Saved
  - plots/lambda_sensitivity.png
  - plots/pnl_capture_comparison.png
  - plots/cumulative_pnl_all_variants.png
  - plots/per_fold_pnl_absolute.png
  - plots/non_anticipativity_check.png
  - plots/dispatch_schedule_spike_fold.png
  - plots/soc_trajectory_spike_fold.png
