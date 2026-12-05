# Experiment: Two-Stage Stochastic MIP vs Deterministic MIP

**Direction:** stochastic_program  
**Iteration:** 1 of 3  
**Date:** 2026-05-09  

---

## Setup

| Parameter | Value |
|---|---|
| n_estimators | 100 |
| Horizon | 38h |
| Folds | 3 (most recent: 2025-08-21, 2025-09-09, 2025-09-28) |
| Forecast hour | 10:00 |
| Scenarios | q10 / q50 / q90 |
| Model | MLForecastXGBoostMultiQuantile |
| Optimizer | BatteryOptimizer (HiGHS MILP) |
| Battery | 2 MWh / 1 MW, RTE 90%, initial SoC=0 |
| PnL evaluation | Actual prices (not forecast) |

---

## Strategies Compared

1. **det_mip_q50**: Deterministic single-scenario MIP on q50 (MSE XGBoost point forecast).  
   `two_stage=False`, 1 scenario.

2. **two_stage_q50_recourse**: Non-anticipativity constraint at h=0; q10/q50/q90 scenarios;
   hour-0 decision shared; recourse (hours 1–37) taken from q50 scenario (scenario index 1).  
   `two_stage=True`, 3 scenarios.

3. **two_stage_q10_recourse**: Same as above but recourse from q10 scenario (index 0, conservative).

---

## Per-Fold Results (EUR PnL on actual prices)

| Fold | Fold Start | det_mip_q50 | two_stage_q50_rec | two_stage_q10_rec |
|---|---|---|---|---|
| 1 | 2025-08-21 | 401.79 | 391.28 | 389.15 |
| 2 | 2025-09-09 | 848.02 | 657.73 | 572.48 |
| 3 | 2025-09-28 | 988.65 | 981.00 | 785.10 |
| **Total** | | **2238.47** | **2030.01** | **1746.74** |
| **Mean/fold** | | **746.16** | **676.67** | **582.25** |

---

## Summary Table

| Strategy | Total PnL | Capture % (3-fold) | vs det_mip_q50 |
|---|---|---|---|
| det_mip_q50 | 2238.47 EUR | 232.4% | +0.0 EUR |
| two_stage_q50_recourse | 2030.01 EUR | 210.8% | -208.46 EUR (-9.3%) |
| two_stage_q10_recourse | 1746.74 EUR | 181.4% | -491.73 EUR (-22.0%) |

Capture % is relative to the perfect-forecast PnL upper bound per fold  
(3 × 321.04 = 963.12 EUR for 3 folds).

Note: These 3 folds span Aug–Sep 2025, which are high-volatility periods.  
All strategies have ~2.7× higher per-fold PnL than the locked 10-fold mean  
(276.46 EUR/fold). Absolute values are not comparable to the locked baseline.  
The key finding is the **within-experiment relative ordering**.

---

## Key Finding

The two-stage formulation (`two_stage=True`, q50 recourse) **consistently
underperforms** the deterministic MIP by **−69.5 EUR/fold (−9.3%)** across
all 3 tested folds (0 wins out of 3).

This confirms the theoretical prediction: non-anticipativity constraints
make the here-and-now decision more conservative (hedged across q10/q50/q90)
but this hedge is penalising when the single-scenario deterministic forecast
already captures the right price direction. The constraint set is strictly
more restrictive, so it cannot improve over the unconstrained formulation.

The q10 recourse path is much worse (−22% vs det), confirming that conservative
scenario selection for the recourse stage significantly hurts PnL.

---

## Solve Times

All optimizations solved in < 0.03s. Adding non-anticipativity linking
constraints (including integer linking of the indicator variable at h=0)
had negligible impact on solve time with 3 scenarios.

---

## Locked Baseline Reference

| | Value |
|---|---|
| Locked baseline (10-fold) | 2764.56 EUR = 85.76% |
| Perfect PnL (10-fold) | 3210.39 EUR |
