# Stochastic Forecasting and Scenario Generation Design

## Purpose

The current forecasting pipeline produces point forecasts that can be converted into one or more price trajectories for battery optimization. This document designs the next layer: calibrated stochastic forecasts and scenario paths for day-ahead electricity price arbitrage.

The goal is not just to create uncertainty bands. The goal is to create scenario paths that are useful for economic decisions:

- statistically calibrated enough that their uncertainty has meaning;
- realistic enough that hourly price dependence is preserved;
- model-agnostic enough to work for `SeasonalNaive`, `MLForecastXGBoost`, random baselines, and future forecasters;
- compatible with `ForecastResult -> OptimizationInput -> BatteryOptimizer`;
- measurable with probabilistic metrics and realized PnL.

The recommended first implementation is a model-agnostic additive residual block bootstrap scenario generator, calibrated from rolling-origin backtests. Quantile and conformal methods should be added after that, because they are valuable but do not by themselves solve the "realistic 24-hour path" problem.

## Existing Integration Points

The current code already has the right boundary for deterministic and multi-scenario optimization:

- `ForecastResult` stores a Polars forecast frame with `ds`, point forecasts, and optional quantile columns.
- `ForecastResult.to_single()` returns one deterministic `OptimizationInput`.
- `ForecastResult.to_quantile_scenarios()` can turn quantile columns into scenario trajectories.
- `OptimizationInput` stores a list of `PriceTrajectory` objects.
- `BatteryOptimizer` treats multiple trajectories as scenarios and averages objective value across scenarios.

Two caveats matter for stochasticity:

1. The current multi-scenario optimizer gives each scenario its own dispatch. This is useful for scenario evaluation, but it is closer to perfect-information scenario optimization than to a true day-ahead stochastic decision.
2. A risk-neutral battery dispatch objective that is linear in price collapses to optimizing against expected prices if the same schedule must be used for every scenario. Scenarios become decision-relevant when we add risk terms, downside constraints, robust constraints, or scenario-tree recourse.

## Notation

Let:

- \(o\) index a forecast origin.
- \(h \in \{1,\dots,H\}\) index forecast horizon.
- \(y_{o,h}\) be the actual price realized at origin \(o\), horizon \(h\).
- \(\hat{y}_{o,h}\) be the point forecast made at origin \(o\), horizon \(h\).
- \(e_{o,h} = y_{o,h} - \hat{y}_{o,h}\) be the additive forecast error.
- \(S\) be the number of scenarios.
- \(\tilde{y}^{(s)}_h\) be scenario \(s\)'s simulated price at future horizon \(h\).
- \(\pi_s\) be scenario probability, with \(\sum_s \pi_s = 1\).

A stochastic forecast for one forecast origin should approximate the conditional distribution:

$$
Y_{o,h} \mid \mathcal{I}_o
$$

where \(\mathcal{I}_o\) is the information available at forecast time. The no-time-travel rule is critical: calibration residuals and covariates must be generated from rolling-origin forecasts, not from fitted-in-sample residuals that see the future.

## Why Not Start With Ratios

A tempting construction is:

$$
r_{o,h} = \frac{y_{o,h}}{\hat{y}_{o,h}}, \qquad \tilde{y}^{(s)}_h = \hat{y}_h r^{(s)}_h
$$

This is fragile for electricity prices:

- day-ahead prices can be zero or negative;
- small denominators make ratios explode;
- negative forecasts or actuals flip the economic interpretation of multiplicative noise;
- ratios distort additive price spikes, which are often what matter for arbitrage;
- independent hourly ratio sampling destroys the shape of the daily curve.

A shifted ratio,

$$
r_{o,h}^{(c)} = \frac{y_{o,h} + c}{\hat{y}_{o,h} + c},
$$

only moves the problem into the arbitrary choice of \(c\). Ratios may be useful later for strictly positive covariates like demand or generation, but price scenarios should start with additive residuals.

## Recommended MVP: Additive Residual Block Bootstrap

### Calibration Data

Run a rolling-origin backtest. For every origin \(o\), store:

$$
\mathbf{e}_o = (e_{o,1}, e_{o,2}, \dots, e_{o,H})
$$

This produces a library of historical error paths. A row-level schema could be:

| Column | Meaning |
|---|---|
| `origin_ds` | forecast origin |
| `target_ds` | timestamp being forecast |
| `horizon` | horizon index |
| `actual` | realized price |
| `prediction` | point forecast |
| `residual` | `actual - prediction` |
| `model_name` | source forecaster |
| `origin_hour`, `origin_dow`, `target_hour`, `month` | conditioning features |

### Scenario Generation

For a new point forecast \(\hat{\mathbf{y}} = (\hat{y}_1,\dots,\hat{y}_H)\), sample full residual vectors \(\mathbf{e}_{j_s}\) from historical calibration origins:

$$
\tilde{y}^{(s)}_h = \hat{y}_h + e_{j_s,h}.
$$

Sampling full paths, rather than individual hourly errors, preserves:

- peak/trough co-movement;
- daily shape errors;
- forecast-origin-specific bias;
- spike clusters;
- temporal dependence across the dispatch horizon.

### Conditional Sampling

The basic sampler is uniform over historical origins:

$$
P(j_s = j) = \frac{1}{N}.
$$

The next refinement is weighted sampling:

$$
P(j_s = j) =
\frac{w(j \mid o_\star)}{\sum_{k=1}^N w(k \mid o_\star)}
$$

where \(o_\star\) is the new forecast origin. Weights can favor matching calendar or market regimes:

$$
w(j \mid o_\star)
= \exp(-\lambda_1 \mathbf{1}_{\text{month mismatch}})
  \exp(-\lambda_2 \mathbf{1}_{\text{weekday mismatch}})
  \exp(-\lambda_3 d(\text{recent volatility}_j,\text{recent volatility}_\star)).
$$

The MVP should start with simple filters before continuous kernels:

- same forecast horizon length;
- same model;
- optionally same month or season;
- optionally weekday/weekend split.

### Centering and Bias

If the point forecaster is biased, raw residual bootstrap will preserve that bias. That can be useful if the bias is real out-of-sample behavior. If we want scenarios centered on the point forecast, use centered residuals:

$$
\bar{e}_h = \frac{1}{N}\sum_{o=1}^N e_{o,h}, \qquad
e'_{o,h} = e_{o,h} - \bar{e}_h.
$$

Then:

$$
\tilde{y}^{(s)}_h = \hat{y}_h + e'_{j_s,h}.
$$

The design choice should be explicit:

- uncentered residuals preserve historical forecast bias;
- centered residuals treat the current point forecast as the conditional mean or median;
- bias-corrected point forecasts should be evaluated before stochastic generation.

### Pros

- Works for every point forecaster.
- Handles negative prices naturally.
- Preserves path-level dependence.
- Easy to explain and test.
- Directly produces `OptimizationInput` trajectories.

### Cons

- Coverage is empirical, not finite-sample guaranteed.
- Sparse regimes can be underrepresented.
- Extreme unseen events are hard to generate.
- If the point model changes materially, old residuals may become stale.

## Conformal Prediction

Conformal prediction is best treated as a calibration layer for intervals, not as a full scenario generator.

For absolute residual scores,

$$
a_i = |y_i - \hat{y}_i|,
$$

the split conformal interval at nominal miscoverage \(\alpha\) is:

$$
C_\alpha(x) =
\left[\hat{f}(x) - q_{1-\alpha},\; \hat{f}(x) + q_{1-\alpha}\right],
$$

where \(q_{1-\alpha}\) is an adjusted empirical quantile of calibration scores. Horizon-specific intervals use:

$$
a_{o,h} = |y_{o,h} - \hat{y}_{o,h}|, \qquad
C_{\alpha,h}(x) =
\left[\hat{f}_h(x) - q_{h,1-\alpha},\; \hat{f}_h(x) + q_{h,1-\alpha}\right].
$$

Under exchangeability, conformal intervals give finite-sample marginal coverage:

$$
P(Y \in C_\alpha(X)) \geq 1 - \alpha.
$$

For time series, exchangeability is not literal. Rolling-origin calibration is the practical compromise: we calibrate on errors that were produced under the same forecasting procedure and similar temporal conditions.

### How To Use Nixtla/StatsForecast

StatsForecast supports `ConformalIntervals(h=..., n_windows=...)`, where `h` is the forecast horizon and `n_windows` controls cross-validation windows. That is attractive for Nixtla-native models such as seasonal exponential smoothing and other StatsForecast models.

For this project's local `SeasonalNaive`, we have two choices:

1. Use StatsForecast's conformal machinery when running StatsForecast models.
2. Implement our own conformal wrapper around rolling-origin residuals.

The second option is more consistent with the current `IForecaster` interface.

### Why Uniform Sampling Inside Conformal Bands Is Weak

Given an interval \([l_h,u_h]\), sampling

$$
\tilde{y}_h \sim \text{Uniform}(l_h,u_h)
$$

is not implied by conformal theory. Conformal intervals provide coverage, not density shape. Uniform sampling also ignores temporal dependence unless we sample a shared latent rank or empirical residual path.

A better use of conformal information is:

- use conformal intervals to evaluate and recalibrate scenario coverage;
- reject or rescale bootstrap scenarios whose empirical coverage is too narrow;
- use conformal residual quantiles as guardrails around generated samples.

## XGBoost Quantile Forecasts

Quantile regression estimates conditional quantiles:

$$
q_\tau(x) = \inf\{q : F_{Y\mid X=x}(q) \geq \tau\}.
$$

It is trained by minimizing the pinball loss:

$$
\rho_\tau(y-q)
= (\tau - \mathbf{1}\{y < q\})(y-q).
$$

Equivalently:

$$
\rho_\tau(u) =
\begin{cases}
\tau u, & u \geq 0 \\
(\tau - 1)u, & u < 0.
\end{cases}
$$

XGBoost supports `objective="reg:quantileerror"` with `quantile_alpha` as a scalar or list of target quantiles. That makes it natural to train:

$$
\tau \in \{0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95\}.
$$

### Quantile Crossing

Quantile crossing can occur:

$$
\hat{q}_{0.10,h} > \hat{q}_{0.50,h}
$$

which violates the CDF interpretation. Before sampling, enforce monotonicity per timestamp:

$$
\hat{q}'_{\tau_1,h} \leq \hat{q}'_{\tau_2,h}
\quad \text{for } \tau_1 < \tau_2.
$$

MVP correction can be simple sorting:

$$
(\hat{q}'_{\tau_1,h}, \dots, \hat{q}'_{\tau_K,h})
= \text{sort}(\hat{q}_{\tau_1,h}, \dots, \hat{q}_{\tau_K,h}).
$$

A later version can use isotonic regression if we want less distortion.

### Turning Quantiles Into Samples

Given monotone quantile predictions \(\hat{q}_{\tau_k,h}\), define an approximate inverse CDF by interpolation:

$$
\hat{Q}_h(u) =
\text{interp}\left(u; (\tau_1,\dots,\tau_K), (\hat{q}_{\tau_1,h},\dots,\hat{q}_{\tau_K,h})\right).
$$

If we draw independent uniforms \(u_{s,h} \sim U(0,1)\), then:

$$
\tilde{y}^{(s)}_h = \hat{Q}_h(u_{s,h}).
$$

But this destroys path structure. Instead, estimate empirical rank vectors from backtests.

For each backtest origin, compute the realized PIT-like rank:

$$
u_{o,h} \approx \hat{F}_{o,h}(y_{o,h})
$$

using the predicted quantile curve. Then sample a full historical rank vector:

$$
\mathbf{u}_{j_s} = (u_{j_s,1}, \dots, u_{j_s,H})
$$

and generate:

$$
\tilde{y}^{(s)}_h = \hat{Q}_h(u_{j_s,h}).
$$

This is an empirical copula approach: marginal distributions come from current quantile forecasts, while cross-hour dependence comes from historical rank patterns.

### Pros

- Produces asymmetric uncertainty.
- Can express heteroskedasticity conditional on features.
- Fits naturally into `ForecastResult` quantile columns.
- Quantile metrics directly evaluate the forecast object.

### Cons

- Quantile crossing must be corrected.
- Quantile calibration is not guaranteed.
- Sparse quantile grids can miss tail shape.
- Independent sampling from quantiles is not enough for dispatch scenarios.

## Random Forecast Baseline

The random forecast should not receive special stochastic logic. It should use the same scenario generation layer as every other point forecaster:

$$
\tilde{\mathbf{y}}^{(s)} = \hat{\mathbf{y}}^{\text{random}} + \mathbf{e}_{j_s}.
$$

That makes baseline comparisons fair: the difference is the point forecast, not the uncertainty generator.

## Proposed Architecture

Add a scenario-generation layer between forecast and optimization:

```text
IForecaster
  -> ForecastResult
  -> ScenarioGenerator.fit(calibration_backtest)
  -> ScenarioGenerator.generate(forecast_result, n_scenarios)
  -> OptimizationInput
  -> BatteryOptimizer / evaluator
```

Suggested module:

```text
src/energy_trading/forecast/scenarios.py
```

Suggested interfaces:

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import polars as pl

from energy_trading.forecast.models.base import ForecastResult
from energy_trading.types import OptimizationInput


@dataclass(frozen=True)
class ScenarioGenerationConfig:
    n_scenarios: int = 100
    random_seed: int | None = 42
    center_residuals: bool = False
    condition_by: tuple[str, ...] = ()


class ScenarioGenerator(ABC):
    @abstractmethod
    def fit(self, calibration_df: pl.DataFrame) -> None: ...

    @abstractmethod
    def generate(self, forecast: ForecastResult, config: ScenarioGenerationConfig) -> OptimizationInput: ...
```

Concrete generators:

```text
ResidualBlockBootstrapScenarioGenerator
ConformalIntervalScenarioGenerator
QuantileInterpolatedScenarioGenerator
EmpiricalCopulaQuantileScenarioGenerator
```

The MVP only needs `ResidualBlockBootstrapScenarioGenerator`.

## Type Changes To Consider

`OptimizationInput` currently assumes uniform scenario weights. Add optional probabilities:

```python
@dataclass(frozen=True)
class OptimizationInput:
    trajectories: list[PriceTrajectory]
    quantity_name: str = "price"
    scenario_probabilities: np.ndarray | None = None
```

Validation:

$$
\pi_s \geq 0, \qquad \sum_s \pi_s = 1, \qquad |\pi| = S.
$$

The optimizer objective should become:

$$
\max \sum_{s=1}^{S} \pi_s
\sum_{b=1}^{B}\sum_{h=1}^{H}
\left[
\tilde{p}^{(s)}_h(v_{s,b,h}-u_{s,b,h})
- c_{d,b}(u_{s,b,h}+v_{s,b,h})
\right].
$$

For uniform probabilities, \(\pi_s = 1/S\), this matches the current behavior.

## Optimizer Semantics: Evaluation vs Real Stochastic Dispatch

Current multi-scenario optimization is:

$$
\max_{\{x_s\}_{s=1}^S}
\sum_s \pi_s R(x_s, \tilde{\mathbf{p}}^{(s)}),
$$

where each scenario has its own dispatch \(x_s\). This is useful to understand the average best dispatch under each scenario, but it is not the decision problem faced before prices realize.

A true day-ahead risk-neutral stochastic dispatch with one shared schedule is:

$$
\max_x
\sum_s \pi_s R(x, \tilde{\mathbf{p}}^{(s)}).
$$

Since \(R\) is linear in price and the feasible set for \(x\) does not depend on scenario, this equals:

$$
\max_x R(x, \mathbb{E}[\tilde{\mathbf{p}}]).
$$

Therefore, under a purely risk-neutral objective, scenarios do not change the optimal schedule beyond the expected price curve.

Scenarios become valuable for decisions if we add one of:

- lower-tail risk penalty;
- chance constraints;
- robust constraints;
- degradation uncertainty;
- imbalance or execution risk;
- scenario-tree recourse where some decisions adapt after partial uncertainty resolves.

## Risk-Aware Dispatch With CVaR

Let \(\Pi_s(x)\) be realized profit under scenario \(s\). Define loss:

$$
L_s(x) = -\Pi_s(x).
$$

Conditional Value at Risk at confidence \(\beta\) can be represented as:

$$
\operatorname{CVaR}_\beta(L)
= \min_{\eta}
\left[
\eta + \frac{1}{1-\beta}\sum_s \pi_s z_s
\right]
$$

subject to:

$$
z_s \geq L_s - \eta, \qquad z_s \geq 0.
$$

A risk-aware maximization objective can be:

$$
\max_x
\mathbb{E}[\Pi(x)]
- \lambda \operatorname{CVaR}_\beta(-\Pi(x)).
$$

Equivalently, we can maximize lower-tail profit CVaR directly. Introduce \(\eta\) as a profit threshold and shortfall variables:

$$
z_s \geq \eta - \Pi_s(x), \qquad z_s \geq 0,
$$

then maximize:

$$
\eta - \frac{1}{1-\beta}\sum_s \pi_s z_s.
$$

This is MILP-compatible because \(\Pi_s(x)\) is linear in dispatch variables and \(z_s\) enters linearly.

## Probabilistic Metrics

### Empirical Quantile Calibration

For quantile level \(\tau\), define:

$$
\widehat{c}_\tau =
\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}\{y_i \leq \hat{q}_{\tau,i}\}.
$$

Calibration error:

$$
\operatorname{CalErr}_\tau = |\widehat{c}_\tau - \tau|.
$$

Aggregate over quantiles and horizons:

$$
\operatorname{CalErr}
= \frac{1}{K H}\sum_{k=1}^{K}\sum_{h=1}^{H}
\left|
\frac{1}{N_h}\sum_o \mathbf{1}\{y_{o,h} \leq \hat{q}_{\tau_k,o,h}\}
- \tau_k
\right|.
$$

### Coverage Probability

For interval \([l_i,u_i]\):

$$
\widehat{\operatorname{Coverage}}
= \frac{1}{N}\sum_{i=1}^N \mathbf{1}\{l_i \leq y_i \leq u_i\}.
$$

For a nominal \(1-\alpha\) interval, coverage error is:

$$
\left|\widehat{\operatorname{Coverage}} - (1-\alpha)\right|.
$$

### Pinball Loss

For quantile \(\tau\):

$$
\operatorname{PB}_\tau
= \frac{1}{N}\sum_i \rho_\tau(y_i - \hat{q}_{\tau,i}).
$$

This should be computed per quantile and per horizon. Mean pinball loss across quantiles is a simple score for quantile forecasts.

### CRPS

The Continuous Ranked Probability Score for forecast CDF \(F\) and observation \(y\) is:

$$
\operatorname{CRPS}(F,y)
= \int_{-\infty}^{\infty}
\left(F(x) - \mathbf{1}\{y \leq x\}\right)^2 dx.
$$

Equivalent expectation form:

$$
\operatorname{CRPS}(F,y)
= \mathbb{E}|X-y|
- \frac{1}{2}\mathbb{E}|X-X'|,
\qquad X,X' \sim F.
$$

For scenario samples \(x_1,\dots,x_M\):

$$
\widehat{\operatorname{CRPS}}
= \frac{1}{M}\sum_{m=1}^{M}|x_m-y|
- \frac{1}{2M^2}\sum_{m=1}^{M}\sum_{j=1}^{M}|x_m-x_j|.
$$

Lower is better. CRPS rewards both calibration and sharpness.

### Weighted Interval Score

For central interval \([l_\alpha,u_\alpha]\) with miscoverage \(\alpha\):

$$
\operatorname{IS}_\alpha(l,u;y)
= (u-l)
+ \frac{2}{\alpha}(l-y)\mathbf{1}\{y<l\}
+ \frac{2}{\alpha}(y-u)\mathbf{1}\{y>u\}.
$$

For \(K\) intervals and median \(m\):

$$
\operatorname{WIS}
= \frac{1}{K + 1/2}
\left[
\frac{1}{2}|y-m|
+ \sum_{k=1}^{K}\frac{\alpha_k}{2}
\operatorname{IS}_{\alpha_k}(l_{\alpha_k},u_{\alpha_k};y)
\right].
$$

WIS is useful when forecasts are represented by quantiles rather than samples.

### Energy Score For Full Paths

Hourly CRPS evaluates marginals. It does not know whether a scenario path has realistic shape. For full \(H\)-dimensional paths, use the energy score:

$$
\operatorname{ES}(F,\mathbf{y})
= \mathbb{E}\|\mathbf{X}-\mathbf{y}\|
- \frac{1}{2}\mathbb{E}\|\mathbf{X}-\mathbf{X}'\|.
$$

The sample estimator is:

$$
\widehat{\operatorname{ES}}
= \frac{1}{M}\sum_m \|\mathbf{x}_m-\mathbf{y}\|
- \frac{1}{2M^2}\sum_m\sum_j \|\mathbf{x}_m-\mathbf{x}_j\|.
$$

This is a better diagnostic for scenario paths than marginal CRPS alone.

## Economic Metrics

The stochastic forecast should also be judged by battery economics.

### Expected Realized PnL

For a schedule \(x\) evaluated against actual prices:

$$
\Pi(x,\mathbf{p}^{\text{actual}})
= \sum_h p^{\text{actual}}_h(v_h-u_h)
- c_d\sum_h(u_h+v_h).
$$

Track:

- mean realized PnL;
- median realized PnL;
- lower-tail PnL quantiles;
- probability of negative PnL;
- drawdown-like sequences across backtest days.

### Regret

Let \(x^\star(\mathbf{p}^{\text{actual}})\) be the perfect-foresight dispatch:

$$
\operatorname{Regret}
= \Pi(x^\star(\mathbf{p}^{\text{actual}}),\mathbf{p}^{\text{actual}})
- \Pi(x,\mathbf{p}^{\text{actual}}).
$$

This directly measures the economic cost of forecast uncertainty.

### EVPI and VSS

For a stochastic program with shared decisions \(x\):

$$
z^{SP} = \max_x \mathbb{E}[R(x,\mathbf{P})],
$$

perfect information value:

$$
z^{PI} = \mathbb{E}\left[\max_x R(x,\mathbf{P})\right],
$$

and expected-value solution:

$$
x^{EV} = \arg\max_x R(x,\mathbb{E}[\mathbf{P}]).
$$

Then:

$$
\operatorname{EVPI} = z^{PI} - z^{SP},
$$

$$
\operatorname{VSS} = z^{SP} - \mathbb{E}[R(x^{EV},\mathbf{P})].
$$

For the current risk-neutral linear battery objective, \(VSS\) is expected to be zero if decisions are shared and only price is uncertain. If it is not zero, that likely means the formulation has scenario-specific decisions, nonlinear risk terms, or scenario-dependent constraints.

## Implementation Roadmap

### Walk-Forward Consumption Rule

For a walk-forward evaluation fold with training window \(T_k\) and test path \(Y_k\), stochastic samples should be calibrated from rolling-origin forecasts wholly inside \(T_k\), not from earlier realized evaluation folds. Formally, build a calibration set

$$
\mathcal{C}_k = \left\{\mathbf{e}_o = \mathbf{y}_{o+1:o+H} - \hat{\mathbf{y}}_{o+1:o+H|o}: o+H \le \max(T_k)\right\},
$$

then sample \(\mathbf{e}_o \sim \mathcal{C}_k\) and add it to the current fold forecast \(\hat{\mathbf{y}}_{k}\). This preserves the deployable information set: every residual path used to score or optimize fold \(k\) would have been observable before the fold forecast was issued.

### Phase 1: Calibration Dataset

- Add a rolling-origin residual collector.
- Store residuals by model, forecast origin, target timestamp, and horizon.
- Ensure future covariates obey no-time-travel discipline.
- Add tests that calibration residuals are generated only from out-of-sample predictions.

### Phase 2: Residual Block Bootstrap

- Implement `ResidualBlockBootstrapScenarioGenerator`.
- Generate `OptimizationInput` with `n_scenarios` trajectories.
- Add optional `center_residuals`.
- Add optional conditioning by season/weekend/hour.
- Add tests for shape, reproducibility, and timestamp alignment.

### Phase 3: Probabilistic Metrics

- Extend `evaluation.metrics` or add `evaluation.probabilistic_metrics`.
- Implement quantile calibration error.
- Implement interval coverage and interval width by horizon.
- Implement sample CRPS.
- Implement WIS.
- Implement energy score for full paths.

### Phase 4: Quantile XGBoost

- Train XGBoost quantile models or use multi-quantile `quantile_alpha`.
- Add quantile columns to `ForecastResult`.
- Enforce monotonic quantiles.
- Evaluate pinball loss and calibration by horizon.

### Phase 5: Quantile-To-Scenario Conversion

- Implement inverse-CDF interpolation.
- Start with independent uniforms as a diagnostic only.
- Add empirical rank-vector sampling for path dependence.
- Compare CRPS, energy score, and PnL against residual bootstrap.

### Phase 6: Risk-Aware Optimization

- Add scenario probabilities.
- Add shared-schedule stochastic optimization or explicit non-anticipativity constraints.
- Add CVaR objective variant.
- Compare deterministic expected-price dispatch, current scenario-specific dispatch, and CVaR dispatch.

## Open Questions

- Should calibration residuals be model-specific, shared across model families, or shrinkage-pooled?
- How much rolling history should be used: all history, last year, same season only?
- Should residuals be centered globally, per horizon, or not at all?
- How should price caps/floors be handled for generated scenarios?
- Are day-ahead auction prices enough, or should balancing/intraday risk be part of the scenario objective?
- What is the correct operational decision: one fixed day-ahead schedule, receding intraday control, or scenario-tree recourse?

## Recommended First Decision

Build residual block bootstrap first. It is the shortest path to useful stochastic scenarios because it works for all point forecasters, handles negative prices, and preserves daily error structure.

Do not start by sampling uniformly inside conformal intervals. Do not start with price ratios. Do add conformal and quantile methods, but use them as calibration and marginal-distribution tools, then preserve path dependence through block residuals or empirical rank vectors.

## References

- Nixtla StatsForecast documentation, "Conformal Prediction". Describes `ConformalIntervals`, cross-validation calibration windows, prediction interval levels, and model-agnostic distribution-free intervals. <https://nixtlaverse.nixtla.io/statsforecast/docs/tutorials/conformalprediction.html>
- Nixtla StatsForecast API documentation, `ConformalIntervals`. Documents `n_windows`, `h`, and `method="conformal_distribution"`. <https://nixtlaverse.nixtla.io/statsforecast/utils>
- Angelopoulos, A. N. and Bates, S. (2023). "Conformal Prediction: A Gentle Introduction." Foundations and Trends in Machine Learning, 16(4), 494-591. DOI: 10.1561/2200000101. <https://www.emerald.com/ftmal/article-abstract/16/4/494/1332423/Conformal-Prediction-A-Gentle-Introduction>
- XGBoost documentation, "XGBoost Parameters". Documents `reg:quantileerror` and `quantile_alpha`. <https://xgboost.readthedocs.io/en/latest/parameter.html>
- XGBoost documentation, "Quantile Regression". Notes Python/R/C support and the possibility of quantile crossing. <https://xgboost.readthedocs.io/en/stable/python/examples/quantile_regression.html>
- Gneiting, T. and Raftery, A. E. (2007). "Strictly Proper Scoring Rules, Prediction, and Estimation." Journal of the American Statistical Association, 102(477), 359-378. DOI: 10.1198/016214506000001437.
- Matheson, J. E. and Winkler, R. L. (1976). "Scoring Rules for Continuous Probability Distributions." Management Science, 22(10), 1087-1096. DOI: 10.1287/mnsc.22.10.1087.
- `scoringrules` documentation, `crps_ensemble`. Gives the CRPS integral and expectation forms and ensemble estimators. <https://scoringrules.readthedocs.io/en/latest/generated/scoringrules.crps_ensemble.html>
- Shapiro, A., Dentcheva, D., and Ruszczynski, A. (2021). "Lectures on Stochastic Programming: Modeling and Theory, Third Edition." SIAM. Chapter 8 discusses deterministic equivalents for finite-scenario stochastic programs. <https://epubs.siam.org/doi/10.1137/1.9781611976595.ch8>
- Rockafellar, R. T. and Uryasev, S. (2000). "Optimization of Conditional Value-at-Risk." Journal of Risk, 2, 21-42. DOI: 10.21314/JOR.2000.038.
