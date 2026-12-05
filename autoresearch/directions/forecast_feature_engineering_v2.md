# Direction: Forecast Feature Engineering v2 — Linear Models, Hour Weighting & Spread Forecasting

**Status:** [todo]  
**Priority:** 1  
**iteration_count:** 0  
**max_iterations:** 4  
**Goal:** Close the remaining ~9% gap to perfect PnL through two complementary angles: (1) linear models with calendar features and economically-weighted training, (2) direct forecasting of the daily price spread and extremes rather than per-hour point prices.

---

## Motivation

The previous forecast direction (v1) focused on covariate lag engineering within XGBoost.
Best result: 90.76% PnL capture (residual_load lag-168). The replicated baseline itself is
already at 90.14% — the marginal value of additional features in the current model family
appears low.

Two untested angles remain:

**1. Linear models with hour-of-day weighting**

We never tried simple linear models. XGBoost is expressive but opaque — it may be
over-fitting to lag patterns and missing interpretable calendar structure. A Ridge or Lasso
regression with calendar features (hour-of-day, day-of-week, month, holiday flags) is:
- Faster to fit (enables rapid iteration)
- Interpretable (we can see which hours are mis-forecast)
- Amenable to sample weighting (amplify the economically important hours)

The key insight: the battery's PnL depends on correctly ranking the cheapest and most
expensive hours, not on minimising MSE uniformly. Hours at the extremes of the daily
price distribution are worth more to get right. We can exploit this by:

a) **Profiling the error distribution by hour-of-day**: identify which hours are
   systematically mis-forecast (likely the early morning low-price hours and the
   evening peak hours).

b) **Sample weighting**: assign higher training weight to observations in those hours.
   In scikit-learn: `Ridge.fit(X, y, sample_weight=w)` where `w[i]` is proportional
   to the economic importance of hour i.

c) **Hour-of-day as a first-class feature**: encode hour-of-day with cyclical encoding
   (sin/cos) or as dummy variables. The price profile has strong 24h seasonality that
   linear models can capture directly.

**2. Direct spread / extreme price forecasting**

The greedy trading strategy (charge in cheapest N%, discharge in most expensive N%) only
needs to correctly identify the *extreme* hours — not forecast every hour accurately.
An alternative objective: forecast the **daily min price** and **daily max price** directly,
then use these to set charge/discharge thresholds.

Why this matters: if we can forecast "tomorrow's cheapest hour will be around 20 EUR and
the most expensive will be around 85 EUR", the battery can set a tighter spread threshold
than the generic percentile-based heuristic. This is directly actionable in
`SimpleBatterySimulator.simulated_trading_pnl()`.

Literature context: spread forecasting in electricity markets is an active research area.
Simple approaches (quantile regression on daily extremes, HAR models on spread) often
outperform full hourly forecast models for dispatch purposes.

---

## Research Questions

**Thread A (linear models + feature engineering):**
1. Which encoding branch produces the largest PnL lift on its own? (Baseline: run each
   branch independently before combining.)
2. Does sample weighting toward economically important hours improve PnL capture even when
   it increases WAPE? (We expect yes — WAPE and PnL are not aligned objectives.)
3. Which explicit interactions (Branch 5) add value beyond the additive features alone?
4. Does a Ridge model with the best feature set beat XGBoost (90.14%) purely through
   better feature engineering, with no model complexity?

**Thread B (spread/extreme forecasting):**
5. Does directly forecasting the daily price spread (max - min) produce better charge/
   discharge thresholds than the current percentile-based approach?
6. What simple model best forecasts daily min/max prices?

---

## Candidate Approaches (simplest first)

### Thread A — Linear models with tree-of-thought feature engineering

**Philosophy:** The model is fixed (Ridge regression, direct multi-step). The only variable
is the feature encoding. Best quantitative finance models are often linear — but over carefully
engineered features that encode the right information about the price-generating process.

**Why Ridge first:** Ridge trains in milliseconds per fold vs seconds for XGBoost. With 5
feature branches × 10 folds, a full sweep takes seconds rather than minutes. This speed is
the point — we want to test many encoding hypotheses cheaply and identify which signals
carry real information. Once the winning feature set is established, we plug it into XGBoost
as a second stage to capture any nonlinear interactions on top. Do not skip ahead to XGBoost
until at least 2 iterations of Ridge evaluation are complete.

We apply **tree-of-thought**: generate diverse encoding hypotheses across multiple branches,
evaluate each independently, then combine the winners. The two raw signals to encode are:

- **Net residual load** (demand − solar − wind): the supply-demand imbalance that drives
  merit-order pricing
- **Price itself**: its own history, regime, and distributional structure

The linear model is the evaluation harness — it cannot learn interactions, so all structure
must be made explicit in the features. This is the constraint that forces creative encoding.

---

**Branch 1 — Calendar structure (what time is it?)**
The price process has known periodicities. Encode them explicitly:
- Hour-of-day: sin/cos at 24h period
- Day-of-week: sin/cos at 7×24h period
- Month: sin/cos at 365.25×24h period
- Hour × day-of-week interaction: 168 dummies capturing the full weekly price profile
- Public holiday flag (DE/LU): Easter, Christmas, public holidays distort the weekly profile
- Working-day flag: weekday vs weekend has a sharper effect than day-of-week alone

**Branch 2 — Price level and regime (what price regime are we in?)**
The price distribution is bimodal (normal market vs stress/negative). Encode the current
regime as a feature rather than letting the model infer it from lags:
- Rolling 7-day mean and std of price (slow-moving regime indicator)
- Rolling 7-day max and min of price (recent range)
- Current price relative to its 30-day percentile rank (0..1, regime position)
- Signed deviation from 24h seasonal mean: `price[t] − mean(price[t-168:t], same hour)`
- Indicator: `price < 0` in any of the last 24h (negative price regime active)
- Indicator: `price > 90th percentile trailing 30 days` (scarcity spike regime)

**Branch 3 — Residual load encodings (what is the supply-demand balance?)**
Beyond the raw lag-168 signal (v1 best), encode the imbalance structure:
- Residual load relative to its 30-day rolling mean (normalised balance)
- Rolling 7-day std of residual load (volatility of balance)
- Rate of change: `residual_load[t] − residual_load[t-24]` (daily momentum)
- Hour-of-day mean of residual load (typical intraday balance profile, lag-168)
- Residual load percentile rank within trailing 168h (position in weekly distribution)
- Ratio: `renewable_generation / demand` (penetration rate, drives negative prices)

**Branch 4 — Price spread and extreme structure (what is the day's opportunity?)**
The battery's PnL depends on the within-day spread. Encode signals that predict it:
- Lag-24 of the previous day's (max − min) spread
- Lag-168 of the same-weekday spread
- Rolling 7-day mean of daily spread (typical opportunity)
- Previous day's hour-of-min and hour-of-max (do extremes cluster at similar times?)
- Rolling 7-day std of daily spread (spread volatility)

**Branch 5 — Cross-signal interactions (explicit products for linear models)**
Since Ridge cannot learn interactions, make them explicit:
- `residual_load_lag168 × sin(hour/24 × 2π)`: renewable imbalance conditioned on time of day
- `price_regime_indicator × price_lag24`: regime-conditional autoregression
- `holiday_flag × hour_of_day_sin`: holiday price profile differs from weekday

---

**Evaluation harness (fixed across all branches):**
- Model: `sklearn.linear_model.Ridge` (α tuned by CV), direct multi-step (one model per h)
- Sample weights: `w[i] = 1 + α × |price_rank_extremity[i]|` where extremity = distance
  of hour i's price from the daily median, normalised. This amplifies the economically
  important hours without discarding others.
- Canonical eval: ForecastValidator, 10 folds, greedy PnL
- Comparison baseline: XGBoost replicated (90.14%) and v1 best (90.76%)
- **XGBoost upgrade:** once the best feature set is identified via Ridge, run it through
  XGBoost as a final step to measure the nonlinear uplift on top of the linear result.
  This is the natural second stage, not a replacement for the Ridge sweep.

**Per-iteration process:**
Each iteration picks 1–2 branches, implements all encodings in that branch, runs the
canonical eval, reports per-branch PnL and per-fold attribution. Then selects the best
encoding per branch and combines winners in the next iteration.

### Thread B — Spread / extreme forecasting

1. **Daily min/max profile**: compute the empirical distribution of (hour of daily min,
   hour of daily max) to establish whether these are predictable from calendar features
   alone.

2. **HAR model on daily spread**: Heterogeneous Autoregressive model on the daily
   (max_price - min_price) time series. Features: lag-1, lag-7, lag-30 of daily spread.

3. **Quantile regression on daily extremes**: train a quantile regressor to forecast
   the p10 and p90 of the hourly price distribution for each day. Use these as the
   charge/discharge thresholds in the greedy simulator.

4. **Modified simulator**: extend `SimpleBatterySimulator.simulated_trading_pnl()` to
   accept optional `charge_threshold` and `discharge_threshold` as absolute price levels
   rather than percentiles. This makes it directly usable with spread forecasts.

---

## Dependencies

- Uses the same canonical evaluation: ForecastValidator, 10 folds, greedy PnL, n=300
  (or equivalent for linear models).
- Thread B may require a small extension to `SimpleBatterySimulator` — keep it minimal.

---

## Current Approach

_To be filled in during Research phase._

---

## Potential Pitfalls

_To be filled in during Research phase._

---

## Experiments

_To be filled in during Experiment phase._

---

## Results

| Model | WAPE | PnL Capture | Notes |
|---|---|---|---|
| XGBoost + residual_load lag-168 (v1 best) | 24.43% ± 9.85% | 90.76% | Carry-over from v1 |
| Replicated XGBoost baseline | 24.37% ± 9.91% | 90.14% | Carry-over from v1 |
| Locked baseline | 24.87% ± 10.03% | 85.76% | Reference |

---

## Analysis

_To be filled in during Evaluate phase._

---

## Next Ideas

_To be filled in during Reprioritize phase._
