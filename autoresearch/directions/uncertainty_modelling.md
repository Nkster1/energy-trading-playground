# Direction: Lightweight Uncertainty Modelling & Scenario Generation

**Status:** [done]  
**Priority:** 2  
**iteration_count:** 4  
**max_iterations:** 4  
**Goal:** Generate price scenarios that are cheap to produce and good enough to feed the stochastic optimizer.

---

## Motivation

The deterministic optimizer takes a single price trajectory and optimizes against it perfectly.
In practice, prices are uncertain — the battery should hedge against bad outcomes, not just
optimize the expected case.

To run a stochastic program we need scenarios. The scenarios need to be:
- Statistically calibrated (cover the true distribution)
- Fast to generate (we run this at decision time, not offline)
- Few enough to keep the MIP tractable (target: 20–50 scenarios)

---

## Research Questions

1. What is the structure of day-ahead price forecast errors? Are they Gaussian, fat-tailed, asymmetric?
2. Can we model residuals with a simple parametric distribution (e.g. Normal, Student-t per hour)?
3. Does a Gaussian copula capture the inter-hour correlation structure adequately?
4. What's the minimum number of scenarios needed for stable stochastic PnL?

---

## Candidate Approaches (simplest first)

1. **Independent Gaussian per hour** — fit mean/std of forecast errors per hour-of-day. Sample independently. Ignores inter-hour correlation.
2. **Gaussian copula** — fit marginals per hour, then use a Gaussian copula for correlation. Captures spread patterns without complex models.
3. **Bootstrap residuals** — resample historical forecast error trajectories. Non-parametric, preserves structure automatically.
4. **Quantile regression** — train a quantile forecaster and derive scenarios from predicted quantiles. Requires changes to the forecasting layer.

Start with (1) and (2). The copula experiment notebook already exists at `experiments/copula_scenario_comparison.ipynb`.

---

## Dependencies

- Requires a good point forecast (direction 1) so residuals are clean.
- The generated scenarios must conform to `OptimizationInputTrajectory` format.

---

## Current Approach

### Quantile XGBoost (implemented, fully tested — discovered in iteration 2)

The implementation was found to already exist in the codebase (written before iteration 1 ran).
Key components:

**`MLForecastXGBoostMultiQuantile`** (`src/energy_trading/forecast/models/ml/mlforecast_xgboost.py`):
- Trains one `MLForecastXGBoost` per quantile level using `objective="reg:quantileerror"` and `quantile_alpha=q`
- Default quantiles: (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95) — configurable
- Enforces monotonicity per timestamp by sorting the quantile vector (column-wise sort of the q_matrix)
- Point forecast = q50 (or nearest available quantile to 0.50)
- Output: `ForecastResult` with columns `{quantity_name}_qNN` for each quantile

**`QuantileInterpolatedScenarioGenerator`** (`src/energy_trading/forecast/scenarios.py`):
- Takes a `ForecastResult` with quantile columns and generates `n_scenarios` price trajectories
- Two modes:
  1. **Independent uniforms** (`use_empirical_copula=False`): draws U(0,1) per scenario and hour, then inverts the per-timestamp quantile curve via linear interpolation. Preserves marginal distributions but destroys cross-hour dependence.
  2. **Empirical copula** (`use_empirical_copula=True`): samples whole historical rank vectors from calibration residuals to preserve cross-hour dependence structure (empirical copula approach).
- Output: `OptimizationInput` with `n_scenarios` `PriceTrajectory` objects

**`ForecastResult`** already has `to_quantile_scenarios()` for direct extraction of quantile trajectories without interpolation.

**Tests** (`tests/test_quantile_xgboost_and_scenarios.py`): 31 tests covering model, monotonicity, scenario generation, copula, and calibration metrics. All pass.

The design is clean and the infrastructure is ready. What is missing is an **experiment** comparing:
1. Point-forecast greedy trading (current baseline)
2. Quantile-based trading using `to_quantile_scenarios([0.10, 0.50, 0.90])`
3. Interpolated scenario trading using `QuantileInterpolatedScenarioGenerator`

This experiment is the goal of iteration 3.

---

## Potential Pitfalls

1. **Monotonicity violations**: XGBoost quantile models are trained independently per level; there is no joint monotonicity guarantee. The current implementation corrects violations with a per-timestamp sort. This is the right approach (simple sort correction is standard), but it means the q10/q50/q90 predictions are no longer truly independent — they have been post-hoc relabeled. For a small number of quantiles (3) the sort correction rarely causes large distortions.

2. **Training cost**: Training 3–7 separate XGBoost models (one per quantile) multiplies wall time by that factor. For the canonical evaluation (10 folds, n_estimators=300), a 7-quantile model is ~7x slower than the point forecast. Practical mitigation: use only (0.10, 0.50, 0.90) for experiment — 3x overhead.

3. **Quantile spread may not improve trading**: The greedy strategy (`simulated_trading_pnl`) uses a fixed percentile threshold on the point forecast. If we substitute q90 for the point forecast to find "expensive" hours and q10 to find "cheap" hours, the wider spread might help identify extremes — but if the model is mis-calibrated (too wide or too narrow), it could hurt. This is the empirical question for iteration 3.

4. **Interpolated scenarios could add noise**: The `QuantileInterpolatedScenarioGenerator` with independent uniforms samples from the marginal distribution at each hour independently. This destroys the daily arc structure (prices are correlated across hours) and could lead the optimizer to schedule charge/discharge at random hours. The empirical copula mode preserves inter-hour correlation but requires calibration residuals. For a meaningful stochastic optimization experiment, empirical copula is preferred.

5. **`ForecastValidator` currently only captures point forecast PnL**: The canonical evaluation loop in the autoresearch process uses greedy PnL with a single point forecast. Extending it to use scenario-based optimization requires running `mip_pnl` with multiple scenarios — which is slower and requires more engineering. For iteration 3, the simplest valid experiment is to replace the point forecast with q10/q50/q90 as separate trading strategies and compare PnL directly under the greedy simulator.

6. **No leakage from quantile targets**: The `MLForecastXGBoostMultiQuantile` inherits the DMS training from `MLForecastXGBoost`, so each quantile model has the same feature matrix. There is no target leakage. The quantile alpha only affects the loss function used during training.

---

## Experiments

### Iteration 4: MIP dispatch vs greedy — stochastic scenario comparison (run: 20260509_035640)

Compared four dispatch strategies on 3 folds (canonical XGBoost params, 38h horizon, forecast_hour=10):

1. **Greedy MSE**: XGBoost point forecast + greedy heuristic (baseline)
2. **MIP MSE**: same point forecast + BatteryOptimizer MILP dispatch (deterministic, single scenario)
3. **MIP q50**: MLForecastXGBoostMultiQuantile q50 + MILP dispatch
4. **MIP 3-scenario**: q10/q50/q90 averaged dispatch (stochastic MIP ensemble)

Script: `experiments/run_uncertainty_modelling_iter4.py`
Results: `experiments/results/uncertainty_stochastic_mip.md`

---

### Iteration 3: Quantile-based trading strategies (run: 20260509_031520)

Compared three greedy trading strategies under the canonical evaluation protocol
(10 folds, n_estimators=300, horizon=38h, forecast_hour=10, test_frequency_days=19,
greedy `simulated_trading_pnl` with percentiles=0.33):

1. **Point forecast** (`MLForecastXGBoost`, MSE objective) — replicates locked baseline
2. **Q50 trading** (`MLForecastXGBoostMultiQuantile` q10/q50/q90, use q50 as point forecast)
3. **Conservative quantile trading** — charge on lowest N% of q10 hours, discharge on highest N% of q90 hours

Script: `experiments/run_uncertainty_modelling_iter3.py`  
Results: `experiments/results/uncertainty_quantile_trading.md`

---

## Results

### Iteration 3 — Quantile-based greedy trading (10 folds)

| Model | Total PnL | Capture % | Delta vs Locked Baseline |
| --- | --- | --- | --- |
| XGB-point(MSE, n=300) | 2893.76 EUR | 90.14% | +129.20 EUR (+4.38%) |
| XGB-multiquantile-q50(n=300) | 2846.93 EUR | 88.68% | +82.37 EUR (+2.92%) |
| XGB-multiquantile-conservative(q10↓,q90↑,n=300) | 2741.55 EUR | 85.40% | −23.01 EUR (−0.36%) |

Locked baseline: 2764.56 EUR (85.76%). Perfect PnL upper bound: 3210.39 EUR.

Per-fold PnL (EUR):

| Fold | Point Forecast | Q50 Trading | Conservative |
| --- | --- | --- | --- |
| 1 | 257.95 | 231.83 | 258.62 |
| 2 | 319.80 | 319.80 | 324.54 |
| 3 | 371.18 | 371.18 | 365.41 |
| 4 | 199.99 | 199.99 | 199.05 |
| 5 | 269.88 | 269.88 | 143.24 |
| 6 | 127.88 | 156.19 | 131.82 |
| 7 | 195.12 | 173.82 | 198.94 |
| 8 | 190.66 | 190.66 | 176.47 |
| 9 | 348.16 | 327.10 | 347.72 |
| 10 | 613.15 | 606.48 | 595.72 |

### Iteration 4 — MIP dispatch vs greedy (3 folds)

| Model | Mean PnL/Fold | Delta vs Greedy (within 3 folds) |
| --- | --- | --- |
| MIP-XGB-MSE | 769.13 +/- 325.53 EUR | +385.14 EUR/fold (+100%) |
| MIP-XGB-q50 | 740.82 +/- 315.24 EUR | +356.83 EUR/fold (+93%) |
| MIP-stochastic-3s(q10/q50/q90) | 696.71 +/- 267.98 EUR | +312.72 EUR/fold (+81%) |
| Greedy-XGB-MSE (same folds) | 383.99 +/- 213.52 EUR | baseline |

All three MIP variants win all 3 folds. Full results: `experiments/results/uncertainty_stochastic_mip.md`

---

## Analysis

### Iteration 3 — Quantile-based greedy trading

**Q50 underperforms the MSE point forecast** by 46.83 EUR (−1.46% capture). This is expected: the
quantile regression objective (pinball loss) is optimized for calibration, not for ranking hours by
price level. The q50 model produces median forecasts that are slightly smoother / more regressed to
the mean than the MSE model, which leads to slightly worse hour-ranking and therefore worse greedy
trading decisions.

**Conservative quantile trading is the weakest strategy** at 2741.55 EUR (85.40% capture), actually
_below_ the locked baseline by 23.01 EUR. The q10/q90 split strategy requires that the model's
uncertainty interval is well-calibrated and wide enough to separate the truly cheap from the truly
expensive hours. In practice, the q10 and q90 signals share a similar ranking structure to q50 (they
are trained on the same features with only a different loss), so the conservative filter doesn't
add new information — it mostly restricts the eligible windows, reducing the number of dispatch
events and losing PnL on fold 5 (−126.63 EUR vs point forecast).

**Key takeaway**: Simple substitution of q10/q90 into the greedy trading loop does not improve PnL.
The value of quantile forecasts, if any, must come from a different mechanism — either:
- Stochastic MIP optimization (scenario-based dispatch), or
- Risk-adjusted objective (e.g. CVaR) that penalizes worst-case outcomes

The plain MSE point forecast at 90.14% remains the best greedy trading baseline.

### Iteration 4 — MIP dispatch vs greedy

**MIP dispatch dramatically outperforms greedy dispatch.** Switching from the greedy heuristic
(charge in cheapest N%, discharge in most expensive N%) to MILP dispatch doubles per-fold PnL
(+100% for MIP-MSE), with all 3 MIP variants winning all 3 folds. This is the most important
finding of this direction: the forecast is not the bottleneck — the dispatch algorithm is.

**Stochastic averaging costs PnL vs deterministic MIP.** The 3-scenario averaged dispatch
underperforms deterministic MIP-MSE by 217.25 EUR over 3 folds (−9.4%). Averaging schedules
across q10/q50/q90 is inherently more conservative: the optimizer must find a schedule that works
reasonably well in all three scenarios, which rules out the aggressive charge/discharge that the
q50 or MSE scenario would individually justify. For a battery where the operator commits to a
schedule ex-ante, this conservatism reduces realized PnL.

**MIP q50 nearly matches MIP MSE.** Only −84.91 EUR difference over 3 folds. The pinball-loss
q50 gives essentially the same dispatch quality as the MSE forecast when fed into a proper optimizer.

**Key insight**: The gain from MIP dispatch (~100% over greedy) dwarfs any forecast improvement
(e.g. residual-load features in direction 1 gave +5% capture vs baseline). The stochastic program
direction should focus on when scenario averaging adds value (regime uncertainty, risk management)
rather than expected PnL maximization.

---

## Next Ideas for stochastic_program direction

The stochastic MIP (q10/q50/q90 averaged dispatch) slightly underperforms deterministic MIP because
averaging conservative and aggressive scenarios yields a mediocre schedule. The right approach is
to use scenario-based optimization only when there is genuine distributional uncertainty that
changes the dispatch decision — e.g. use CVaR on worst-case scenarios, or implement first-stage /
second-stage recourse to let the schedule adapt after price revelation. Alternatively, investigate
whether a larger scenario set (15–50 scenarios from `QuantileInterpolatedScenarioGenerator` with
empirical copula) provides enough diversity to improve average-case PnL over the deterministic MIP.
