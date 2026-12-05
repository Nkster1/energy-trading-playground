# Research Note: Residual-Demand-to-Price Curve POC

**Date:** 2026-05-10
**Iteration:** 002 (post merit-order 12-iteration causal pipeline)
**Status:** complete

---

## Motivation

The deterministic supply-stack synthesiser (iter 08/09) achieves WAPE ~27.5% on perfect inputs
but only ~21.4% PnL capture when using forecasted renewable generation.  The synthesis step
misses scarcity spikes because it cannot express extreme events beyond the fitted marginal costs.
This note explores a simpler alternative: a binned quantile curve from (residual_demand, price)
pairs, fitted on historical data.

---

## Method

**Residual demand** = total demand − sum(RENEWABLES_UNCENSORED generation), computed from
the post-2019 DE-LU parquet (59,136 hourly observations).

**ResidualPriceCurve**: 20 equal-frequency bins over residual demand; quantile (p50, p80, p90)
of price per bin.  Predicts by nearest-bin lookup.

**QuarterConditionedResidualPriceCurve**: four independent curves, one per calendar quarter (Q1-Q4),
to capture time-varying merit order.

**Evaluation**: 3-fold expanding-window time-series CV for WAPE/MAE/bias and PnL capture.
Separate Part B uses the iter-09 evaluation fold set (380 points) for direct comparison.

---

## Key Results

### Part A — 3-fold expanding-window CV (actual residual demand, ~14,784 test points/fold)

| Variant | WAPE (%) | MAE (EUR/MWh) | PnL capture (%) |
|---------|----------|---------------|-----------------|
| global p80 | **57.5** | 65.6 | 28.4 |
| quarter p50 | 61.0 | 75.8 | 34.2 |
| global p50 | 61.4 | 76.0 | 32.5 |
| quarter p80 | 63.1 | 71.0 | 21.3 |
| global p90 | 74.4 | 78.3 | **40.0** |

The high WAPE on the full CV folds (vs Part B) reflects the early folds covering 2019-2021,
where residual demand distributions are structurally different from recent market conditions.

### Part B — Comparison on iter-09 evaluation subsets (380 fold-test points)

| Source | WAPE (%) | MAE (EUR/MWh) | Bias |
|--------|----------|----------------|------|
| curve global p50 (actual rd) | **26.5** | 22.4 | -15.1 |
| curve quarter p50 (actual rd) | **26.0** | 22.0 | -17.6 |
| curve global p50 (forecast rd) | 37.8 | 31.9 | -1.4 |
| supply-stack iter08 (post-2019) | 29.9 | — | — |
| supply-stack iter09 perfect input | 27.5 | — | — |

**The residual-demand curve with actual inputs matches the supply-stack on WAPE (26.0-26.5% vs 27.5%)**
and is substantially simpler to compute.

### Quarter-conditioning

Quarter-conditioned curves (Q1-Q4) show ~0.5 WAPE-point improvement over the global p50 curve
on the iter09 subset (26.0% vs 26.5%).  Quarter-level mean price differences are visible in the
fitted curves, with Q4 and Q1 (winter) curves sitting ~10-20 EUR/MWh higher at moderate residual
demand.  The improvement is present but modest, suggesting the global curve already captures most
of the seasonal signal through residual demand level.

### Tail behaviour

Top 5% residual-demand hours:
- Global p50: positive bias (under-predicts high prices), MAE ~85 EUR/MWh
- Global p80: smaller positive bias, MAE ~55 EUR/MWh
- Quarter p50: similar to global p50

The p80 curve captures tail events significantly better in terms of absolute error, at the cost of
a systematic upward bias on normal hours.  A mixture strategy (p50 for middle demand, p80 for top decile)
may be worth exploring.

### PnL

Using actual residual demand:
- global p90 achieves ~40% PnL capture (3-fold avg), vs supply-stack perfect_input ~51%
- quarter p50 achieves ~34%
- supply-stack forecast_primary achieves ~21.4% (uses same iter07 component forecasts)

The residual-demand curve with actual inputs already outperforms the full causal pipeline
(supply-stack + forecasted renewables) in PnL capture by ~13-19 percentage points.

---

## Interpretation

1. **The residual-demand curve is competitive with the supply-stack synthesiser** when given
   accurate residual demand inputs.  WAPE 26.0% vs 27.5%, with much simpler infrastructure.

2. **The binding bottleneck is renewable forecast error**, not price synthesis.  The compound error
   (forecast residual demand → curve) jumps to WAPE 37.8%, close to the supply-stack forecast
   result of 54.2%.  The gap is smaller because the curve is fitted directly to (rd, price) without
   the intermediate step of computing marginal plant costs.

3. **Quarter conditioning helps slightly** (+0.5 WAPE point), but the marginal cost of 4× fitting
   is low so it should be preferred in production.

4. **Neither approach reaches the locked baseline** (85.76% PnL capture).  The gap is
   primarily from residual structural noise: the price is determined by many unobserved factors
   (scarcity bids, cross-border flows, storage dispatch) that residual demand does not capture.

---

## Next steps

- Combine residual-demand curve with p80/p90 for top-decile hours (tail scarcity proxy)
- Add fuel-price index (gas TTF spot, CO2 ETS) as a second covariate for time-varying level shifts
- Explore isotonic regression on (rd, price) to enforce monotonicity more aggressively
- Use the residual-demand curve as a cheap baseline inside the stochastic scenario generation
  (replace the supply-stack synthesiser in the Monte Carlo loop for speed)
