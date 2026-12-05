# Scarcity Spike Event Model Design

**Status:** Design only — no implementation yet.
**Date:** 2026-05-10
**Context:** Task 005 of autoresearch single-workspace series.

---

## Background and motivation

The locked XGBoost direct-price baseline achieves 85.76% PnL capture. The current best model
(XGBoost + residual_load features) achieves 90.76%. The causal merit-order pipeline achieved only
21.39% PnL because median forecasts cannot generate scarcity spikes — the p50 trajectory assigns
near-zero probability to extreme price events, so the optimizer dispatches as if the market is always
normal.

Task 003 proved that stochastic MIP with non-anticipative constraints and linear PnL is exactly
equivalent to mean-price deterministic optimization. The only path to genuine tail-risk hedging is
a CVaR objective extension. This design document specifies the stochastic layer that feeds CVaR-aware
dispatch.

The core insight: spike events (price > p90 of trailing 30-day distribution) are **predictable in
probability** even when their magnitude is not predictable exactly. A binary classifier trained on
physical market features (residual demand, renewable output, recent price regime) can output P(spike)
per hour. These probabilities feed scenario generation, which feeds a CVaR-extended optimizer.

---

## 1. Candidate event labels

### 1.1 Scarcity spike

**Definition:** An hour h is a scarcity spike if:

```
price[h] > p90_trailing_30d[h]
```

where `p90_trailing_30d[h]` is the 90th percentile of `price[h-720 : h]` (trailing 720 hours = 30
days). The threshold floats with market conditions, making it stationary in probability even as the
nominal price level shifts.

**Empirical base rates (post-2019, DE-LU, 58,439 eligible hours after 720h warm-up):**

| Year | Spike rate | Notes |
|------|-----------|-------|
| 2019 | 9.0% | Normal market |
| 2020 | 11.7% | COVID demand dip, volatile |
| 2021 | 17.8% | Gas price run-up begins |
| 2022 | 15.1% | Energy crisis peak |
| 2023 | 9.1% | Market normalization |
| 2024 | 11.4% | |
| 2025 | 10.2% | (partial year, through Sep) |
| **Overall** | **12.2%** | **7,102 spike hours** |

The overall rate exceeds 10% because the p90 threshold is floating, not fixed — extreme regimes (2021,
2022) generate clusters of high-priced hours that all exceed each other's trailing p90.

**Spike rate by hour of day** (strong diurnal pattern):

| Hours | Rate | Notes |
|-------|------|-------|
| 00-03 | 0.4–0.7% | Night-time, renewables irrelevant |
| 04 | 9.4% | Pre-dawn ramp |
| 05-07 | 20–27% | Morning peak |
| 08-14 | 5–12% | Solar suppresses spikes midday |
| 15-16 | 12–25% | Solar declining, demand persists |
| 17-18 | 40–42% | Evening peak (highest spike rate) |
| 19-20 | 12–26% | Evening wind-down |
| 21-23 | 0.7–3.2% | Night settling |

**Spike rate by month** (less pronounced, moderate summer effect):

| Month | Rate | Notes |
|-------|------|-------|
| Jan | 13.8% | Winter heating demand |
| Feb | 4.8% | Low (anomalous; solar low but demand also low) |
| Mar | 10.5% | |
| Apr-May | 9–10% | Spring shoulder |
| Jun | 17.2% | Summer A/C and wind lull |
| Jul | 13.3% | |
| Aug | 16.4% | Summer peak |
| Sep | 13.0% | |
| Oct | 9.9% | |
| Nov | 16.2% | Autumn heating onset |
| Dec | 11.6% | |

**Spike magnitude distribution** (conditional on price > trailing p90):

| Percentile | Price (EUR/MWh) |
|---|---|
| p10 | 51.1 |
| p25 | 71.4 |
| p50 | 136.4 |
| p75 | 233.4 |
| p90 | 405.0 |
| p95 | 499.9 |
| p99 | 681.0 |
| max | 936.3 |

The spike magnitude is heavily right-skewed and log-approximately distributed. The excess over the
p90 threshold has median 13.1 EUR/MWh, p90 excess 77.7 EUR/MWh, and p99 excess 210.6 EUR/MWh.

**Temporal clustering:** Spikes are strongly autocorrelated. Lag-1h autocorrelation = 0.683;
lag-2h = 0.435; lag-6h = 0.076. This means spikes occur in blocks of ~2–4 consecutive hours, not
isolated single hours. The scenario generator must replicate this structure.

### 1.2 Negative spike (renewable oversupply)

**Definition:** An hour h is a negative spike if `price[h] < 0`.

**Empirical base rates (post-2019, 59,136 hours with non-null price):**

| Year | Negative rate | Notes |
|------|-------------|-------|
| 2019 | 2.41% | 211 hours |
| 2020 | 3.39% | 298 hours |
| 2021 | 1.59% | 139 hours |
| 2022 | 0.80% | High gas price suppressed renewables curtailment |
| 2023 | 3.42% | 300 hours |
| 2024 | 5.20% | 457 hours |
| 2025 | 8.01% | 525 hours (Jan–Sep only — **accelerating trend**) |
| **Overall** | **3.38%** | **2,000 hours total** |

The upward trend in negative price frequency (2022→2025) reflects increasing solar and wind capacity
outpacing grid flexibility. By 2025, 8% of hours carry negative prices — battery arbitrage is
increasingly dominated by the buy-negative-sell-peak cycle.

**Negative price distribution (conditional on price < 0):**

| Percentile | Price (EUR/MWh) |
|---|---|
| p1 | -110.6 |
| p5 | -58.8 |
| p10 | -39.9 |
| p25 | -13.9 |
| p50 | -3.2 |
| mean | -13.0 |

Negative prices cluster at midday (solar peak): hours 10–14 carry 9–12% negative rates vs 0–3%
at other hours.

### 1.3 Stress period (extreme price regime)

**Definition:** A stress period is a sequence of consecutive hours where `price[h] > 2 × mean_trailing_30d[h]`.

**Empirical base rates:**

| Year | Stress rate | Hours | Notes |
|------|------------|-------|-------|
| 2019 | 0.17% | 14 | Near-normal market |
| 2020 | 2.39% | 210 | COVID volatility |
| 2021 | 1.63% | 143 | Gas crisis building |
| 2022 | 4.24% | 371 | Energy crisis peak |
| 2023 | 1.83% | 160 | Post-crisis normalization |
| 2024 | 4.39% | 386 | Second volatility surge |
| 2025 | 2.93% | 192 | (partial year) |
| **Overall** | **2.53%** | **1,476** | |

Stress runs (consecutive hours, minimum 3h): 189 runs, mean length 5.2h, maximum 23h.
The 2022 and 2024 peaks reflect gas price spikes (TTF correlation) and demand-supply imbalances.

---

## 2. Causal features available now (from existing data)

All features below are computable from the existing `DE_LU_market_data_20150101_20251001.parquet`
parquet without fetching additional data. They are available for a forecast produced at time t for
hour h, assuming h is in the day-ahead horizon (t = day before, 12:00 CET).

### 2.1 Core physical features

**Residual demand level and rank**
- `resid_demand[h]` = `demand[h] - sum(RENEWABLES_UNCENSORED[h])` in MW
- `rd_pctile_168h[h]` = empirical rank of `resid_demand[h]` within trailing 168h window (0–1)
- Correlation with spike label: 0.456 (strongest single feature)
- Top-5% residual demand hours have 63.6% spike rate vs 9.4% for bottom-95%

**Wind capacity factor**
- `cf_wind[h]` = `(gen_wind_onshore[h] + gen_wind_offshore[h]) / (cap_wind_onshore[h] + cap_wind_off[h])`
- Correlation with spike: -0.249 (high wind suppresses spikes)
- Available post-2019 with reasonable capacity data quality

**Solar production fraction**
- `cf_solar[h]` = `gen_solar[h] / cap_solar[h]`
- Correlation: -0.116 (weaker than wind; solar only active daytime)
- Use lagged (h-24) version to simulate day-ahead forecasting without look-ahead

**Demand level**
- `demand[h]` in MW
- Correlation with spike: 0.246

### 2.2 Temporal features

- `hour_sin[h]` = sin(2π × hour/24), `hour_cos[h]` = cos(2π × hour/24) (strong signal — see §1.1)
- `month_sin[h]` = sin(2π × month/12), `month_cos[h]` = cos(2π × month/12)
- `day_of_week[h]` ∈ {0, 1, ..., 6} (weak signal for spikes; stronger for negative prices)
- Binary `is_weekday[h]` and `is_peak_hour[h]` (hours 07–22)

### 2.3 Recent price regime features

- `p90_trailing_30d[h]` = trailing 30-day p90 of price (720h rolling window)
- `mean_trailing_7d[h]` = trailing 7-day mean of price (168h rolling window)
- `std_trailing_30d[h]` = trailing 30-day standard deviation of price
- `p90_trailing_7d[h]` / `mean_trailing_7d[h]` = ratio indicating current price volatility state
- `price_lag_1h[h]` = price at h-1 (strongest feature in logistic regression, coefficient 9.3 on
  standardized scale; but note this is **in-sample** — for true day-ahead use, lag-24h is safe)
- `price_lag_24h[h]` = same hour yesterday (day-ahead safe)
- `price_lag_168h[h]` = same hour last week (day-ahead safe)

### 2.4 Binary categorical features

- `is_demand_top20pct_168h[h]` = 1 if `demand[h]` > 80th percentile of trailing 168h demand
- `is_negative_price_yesterday[h]` = 1 if same hour previous day had negative price
- `is_spike_previous_hour[h]` = 1 if price[h-1] > p90_trailing[h-1] (only for 15-min ahead; not
  valid for day-ahead)

### 2.5 Feature ranking for baseline model

Logistic regression (standardized) on post-2019 data, 60/40 temporal split:

| Rank | Feature | Std. Coefficient | Notes |
|------|---------|-----------------|-------|
| 1 | p90_trailing | -12.1 | High recent p90 → spike less likely (relative) |
| 2 | price_lag_1h | +9.3 | **In-sample only** — use lag-24h for day-ahead |
| 3 | resid_demand | +1.4 | |
| 4 | cos_month | -1.2 | Seasonal cycle |
| 5 | solar | -1.0 | |
| 6 | cos_hour | -0.9 | Diurnal cycle |
| 7 | total_renewables | -0.8 | |
| 8 | demand | +0.8 | |
| 9 | std_trailing | +0.6 | High volatility regime → more spikes |

Brier score (logistic regression): **0.0417** vs baseline (predict mean) 0.0912 — a 54% reduction
in Brier loss using only features available in the parquet.

---

## 3. Missing external features (cannot fetch without new data sources)

These features would materially improve the classifier but require additional data pipelines. Each
is listed with source, approximate benefit, and acquisition effort.

### 3.1 Numerical Weather Prediction (NWP) for wind/solar

- **What:** 36h-ahead wind speed (100m hub height) and solar irradiance for DE-LU grid nodes.
  Typically from ECMWF HRES or DWD ICON.
- **Why critical:** Generation `gen_wind_onshore[h]` is an observed quantity — not available for
  day-ahead forecasting. NWP replaces the observed CF with a forecast CF. Without NWP, the wind CF
  feature has look-ahead leakage in production.
- **Source:** Open-Meteo API (free, 7-day history + forecast), or ERA5 reanalysis (historical).
- **Effort:** Medium — new data pipeline, ~1 day implementation. Open-Meteo provides REST JSON.
- **Estimated spike classifier improvement:** -15 to -20 Brier points (rough estimate; NWP wind
  accounts for most renewable forecast error).

### 3.2 Generator outage reports (ENTSO-E Unavailability)

- **What:** Scheduled and unscheduled outages for thermal power plants (gas, coal, nuclear during
  pre-2023). Published via ENTSO-E Transparency API (query type `query_aggregate_water_reservoirs_and_hydro_storage`
  and `query_unavailability_of_production_units`).
- **Why critical:** A 2-GW gas outage during peak hours can cause a scarcity spike that is
  completely invisible in generation or demand data. This is the "residual" driver of extreme spikes
  that residual demand alone misses.
- **Source:** ENTSO-E Transparency API — already integrated in `ENTSOERawDataManager`; outage
  queries were mentioned in Task 001 as available but not fetched.
- **Effort:** Low — extend `ENTSOERawDataManager` with one additional query type.
- **Estimated improvement:** high for extreme spike hours (>p99 price events); moderate overall.

### 3.3 Gas spot prices (TTF)

- **What:** Dutch TTF natural gas spot/day-ahead price (EUR/MWh). The single most important
  external driver of gas marginal cost → coal-gas crossover → price level during scarcity.
- **Why critical:** The stress period rate correlation with TTF gas price is strongly positive
  (2022 stress rate = 4.24% coincides with 2022 TTF peak at ~300 EUR/MWh). Gas sets the marginal
  price in >60% of DE-LU hours during scarcity periods.
- **Source:** ENTSO-E does not provide fuel prices. Sources: Quandl/ENTSOG, ICE/EEX market data,
  or proxied via EEX API (commercial). Free alternative: ECB/Eurostat provide monthly gas prices
  with 30-day lag — insufficient for day-ahead.
- **Effort:** Medium-high — commercial data source required for real-time. For backtesting, TTF
  historical prices are available from EEX website scraping or Investing.com.
- **Estimated improvement:** key for spike *level* forecasting; less for spike *occurrence* classification.

### 3.4 CO2 certificate prices (EUA futures)

- **What:** EU Allowance (EUA) carbon price, EUR/tonne CO2. Shifts coal-gas marginal cost
  crossover: at >80 EUR/t CO2 (as in 2023), gas is cheaper per MWh than hard coal → different
  merit order than 2015.
- **Source:** Same as TTF — EEX or ICE. ICE provides historical EUA futures for free via their
  data platform. ECB publishes daily carbon prices.
- **Effort:** Low — available as daily time series, can be forward-filled to hourly.
- **Estimated improvement:** significant for multi-year models; moderate for short-window models
  (CO2 is slow-moving, captured partly by trailing price mean).

### 3.5 Cross-border transmission capacity (NTC)

- **What:** Net Transfer Capacity day-ahead between DE-LU and neighboring zones (FR, NL, AT, CH,
  PL, DK, SE). Binding NTC constraints cause price spikes during high import/export periods.
- **Source:** ENTSO-E Transparency API (`query_net_transfer_capacity_dayahead`). Was identified
  in Task 001 but not implemented.
- **Effort:** Low — ENTSO-E API already integrated; one new query function needed.
- **Estimated improvement:** moderate — useful for 2021-2022 crisis periods when transmission
  was binding.

---

## 4. Simple baseline model design

### 4.1 Task specification

**Binary classification:** given features available at 12:00 CET on day D-1, predict whether
each of the 24 hours in day D will be a scarcity spike (price > trailing_30d_p90).

**Note:** do not implement in this task — design only.

### 4.2 Training data preparation

1. Load `DE_LU_market_data_20150101_20251001.parquet`, filter to post-2019 (cutoff 2019-01-01).
2. Compute the spike label `y[h]` = int(price[h] > p90_trailing_30d[h]) for each hour, dropping
   the first 720 hours (warm-up). This yields ~58,439 labeled observations.
3. Construct feature matrix `X` using only **day-ahead safe** features (i.e., no leakage from
   future observation). The safe subset:
   - `resid_demand_lag24h` — actual residual demand from same hour yesterday
   - `demand_lag24h` — same hour yesterday demand
   - `cf_wind_lag24h` — wind capacity factor from same hour yesterday
   - `cf_solar_lag24h` — solar CF from same hour yesterday
   - `total_renewables_lag24h` — total uncensored renewable output lag 24h
   - `hour_sin`, `hour_cos` — deterministic temporal encodings
   - `month_sin`, `month_cos` — deterministic temporal encodings
   - `day_of_week` — one-hot or integer
   - `p90_trailing_30d` — computed from prices up to 12:00 CET day D-1 (safe)
   - `mean_trailing_7d` — trailing 7-day price mean (safe)
   - `std_trailing_30d` — trailing 30-day price std (safe)
   - `price_lag_24h` — price at same hour yesterday (safe)
   - `price_lag_168h` — price at same hour last week (safe)
   - `rd_pctile_168h_lag24h` — residual demand percentile rank from lag-24h observation
4. Handle missing values: forward-fill capacity columns; mean-impute remaining NaN after
   asserting fraction < 1%.

### 4.3 Model specification

**Logistic regression** (primary baseline for interpretability):
- Solver: `lbfgs` with L2 regularization, C=1.0 (tuned via 3-fold time-series CV on C ∈ {0.01, 0.1, 1, 10}).
- Features: all 14 safe features from §4.2 after StandardScaler normalization.
- No polynomial terms for baseline (add for extended model).

**Optional extension** (XGBoost classifier, for comparison):
- `max_depth=4`, `n_estimators=200`, `learning_rate=0.05`, `subsample=0.8`.
- Same features + interaction features (resid_demand × hour_cos, cf_wind × month_sin).

### 4.4 Training protocol

- **Expanding window cross-validation:** 3 folds.
  - Fold 1: train 2019-2020, test 2021.
  - Fold 2: train 2019-2021, test 2022.
  - Fold 3: train 2019-2022, test 2023-2024.
- **Why expanding window:** avoids look-ahead; respects regime changes.
- **Class imbalance:** spike rate ~12%; do NOT oversample or weight. Calibrated probability is
  what matters, not classification accuracy. Use `class_weight=None` with logistic regression and
  calibrate via Platt scaling if Brier score exceeds 0.065.

### 4.5 Evaluation metrics

- **Brier score** (primary): `BS = mean((p[h] - y[h])^2)` per fold. Target: BS < 0.07.
  Reference: naive mean-rate baseline achieves BS ≈ 0.107 (= 0.122 × 0.878) at 12.2% base rate.
  Current logistic (in-sample, lag-1h leakage): BS = 0.0417. Day-ahead safe version will be higher.
- **AUC-ROC:** secondary metric. Target: AUC > 0.80.
- **Calibration (Brier decomposition):** decompose into reliability (calibration) + resolution
  (sharpness). High reliability means predicted P(spike) = 0.2 → actual 20% of hours are spikes.
- **PnL lift** (ultimate metric): run `SimpleBatterySimulator` with and without spike probability
  adjustment (Option C in §7) to measure PnL capture improvement.

### 4.6 Expected outputs

The classifier outputs, per hour h in the forecast horizon:
- `p_spike[h]` ∈ [0, 1]: probability that hour h is a scarcity spike
- `p_neg[h]` ∈ [0, 1]: probability that hour h is a negative price (separate classifier, same design)
- These probabilities are consumed by the scenario generator (§5) and the dispatch integrator (§7)

---

## 5. Stochastic scenario generation

Given `p_spike[h]` for h = 0, 1, ..., H-1 from the classifier, generate N independent price
scenarios that respect both the mean-price trajectory and the spike probability structure.

### 5.1 Scenario structure

Each scenario s is a price trajectory `P[s, h]` for h = 0..H-1, decomposed as:

```
P[s, h] = P_base[h] + S[s, h]
```

where:
- `P_base[h]`: base price trajectory from the existing XGBoost direct-price forecaster
  (point forecast or quantile p50 trajectory)
- `S[s, h]`: spike overlay for scenario s, equal to 0 for non-spike hours and sampled from the
  empirical spike magnitude distribution for spike hours

### 5.2 Step-by-step generation algorithm

**Input:** `p_spike[h]` (H-vector), `P_base[h]` (H-vector), N (number of scenarios)

**Step 1: Spike occurrence sampling with temporal correlation**

Spikes are not independent hour-by-hour; they cluster (lag-1h autocorrelation = 0.683). Use a
first-order Markov chain calibrated to the empirical transition matrix:

```
P(spike[h] | not_spike[h-1]) = alpha[h]   # marginal entry rate
P(spike[h] | spike[h-1]) = beta[h]        # persistence rate
```

Calibrate alpha and beta from data such that the stationary spike rate matches `p_spike[h]`:
```
alpha[h] = p_spike[h] × (1 - beta[h]) / (1 - p_spike[h] × (beta[h] - 1) - beta[h])
```

Empirical estimates (post-2019 unconditional):
- beta (persistence) ≈ 0.68 (from lag-1h autocorrelation)
- alpha (entry from non-spike) ≈ 0.05

For a given `p_spike[h]`, adjust alpha and beta while maintaining the empirical beta:
```
beta = 0.68   # fixed empirical
alpha[h] = p_spike[h] × (1 - beta) / (1 - p_spike[h] × beta)
```

**Step 2: For each scenario s, sample spike indicator sequence**

```python
spike_seq[s, 0] = Bernoulli(p_spike[0])
for h in 1..H-1:
    if spike_seq[s, h-1] == 1:
        spike_seq[s, h] = Bernoulli(beta)
    else:
        spike_seq[s, h] = Bernoulli(alpha[h])
```

**Step 3: Sample spike magnitudes**

For each hour h where `spike_seq[s, h] = 1`, sample the spike magnitude from the empirical
conditional distribution `(price | price > trailing_p90)`. Implement as:

```python
# Fit log-normal to empirical spike prices
# mu_spike, sigma_spike fit to post-2019 spike prices (n=7,102 hours)
# Empirical: p50=136.4, p90=405.0 → log-normal fit:
mu_spike = log(136.4) ≈ 4.92
sigma_spike = (log(405.0) - log(136.4)) / 1.28 ≈ 0.85  # 90th-10th of normal

# Sample
magnitude[s, h] = lognormal(mu_spike, sigma_spike)
```

Clamp magnitude to [trailing_p90[h], 936.3] (observed maximum).

**Step 4: Construct negative price scenarios**

For negative spike hours, use a separate second Bernoulli draw for each h with `p_neg[h]`.
Negative price magnitude: sample from empirical distribution `(price | price < 0)` — approximately
reflected exponential with mean -13.0 EUR/MWh and heavy left tail.

**Step 5: Assemble scenario trajectories**

```python
P[s, h] = P_base[h] if spike_seq[s, h] == 0 else magnitude[s, h]
# If negative spike sampled, override with negative magnitude
```

**Step 6: Validate scenario fan (calibration check)**

After generating N scenarios, verify:
- `mean(P[s, h] for s in 1..N) ≈ P_base[h]` (mean-preserving property; tolerance ±5 EUR/MWh)
- Empirical coverage of actual spikes: fraction of actual spike hours covered by scenario fan ≥ 90%
  at nominal 90% confidence level

### 5.3 Required hyperparameters

| Parameter | Default | Tunable range | Notes |
|-----------|---------|---------------|-------|
| N (scenarios) | 20 | 10–100 | CVaR accuracy improves with N; 20 is sufficient for α=0.9 |
| beta (Markov persistence) | 0.68 | 0.5–0.8 | Empirical; recalibrate per year |
| mu_spike, sigma_spike | 4.92, 0.85 | — | Refit on rolling 365-day window |
| Negative fraction | 0.034 | — | From classifier; year-specific |

### 5.4 Anti-correlation structure

Scarcity at hour h implies reduced probability at adjacent off-peak hours (physical: once a plant
comes online to serve scarcity at h=17:00, it is likely still running at h=18:00 — already captured
by Markov persistence — but the grid rebalances after the event ends). The Markov chain naturally
handles within-block clustering. For between-block anti-correlation (if spike at h=06:00, slight
reduction in spike probability at h=12:00 of same day), apply a mild dampening:

```python
# After sampling spike_seq, for each spike block [h_start, h_end]:
suppression_window = [h_end + 1, h_end + 4]  # 4 hours post-block
for h in suppression_window:
    if spike_seq[s, h] == 1:
        # Resample with 50% reduced probability
        spike_seq[s, h] = Bernoulli(0.5 × alpha[h])
```

This is a design choice to prevent scenario fan from having unrealistic double-spike patterns
within the same 24h window. Calibrate against empirical joint distribution.

---

## 6. Required calibration plots (specification)

Do not generate these in this design task — they must be produced by the implementation subagent
as part of the evaluation protocol.

### Plot 1: Spike occurrence frequency map

- **X-axis:** hour of day (0–23)
- **Y-axis:** month (Jan–Dec)
- **Color:** empirical spike occurrence rate (%) for each (hour, month) cell
- **Data:** post-2019 DE-LU parquet, all available years
- **Purpose:** verify that the Markov chain alpha values vary correctly across the 24×12 grid

### Plot 2: Reliability diagram (spike classifier)

- **X-axis:** predicted probability P(spike), binned into deciles [0–0.1], [0.1–0.2], ...
- **Y-axis:** actual fraction of spike hours within each predicted-probability bin
- **Diagonal:** perfect calibration line
- **Include:** histogram of predicted probabilities (sample size per bin)
- **Expected result:** near-diagonal for logistic regression; log-linear for XGBoost (needs
  Platt scaling)
- **Purpose:** confirm that `p_spike[h] = 0.3` truly means 30% of those hours are spikes

### Plot 3: Generated scenario fan vs empirical price distribution

- **Structure:** 3-panel figure for a representative week (7 days, 168 hours):
  - Panel 1: Actual prices (gray line) + base forecast (blue line)
  - Panel 2: 20 generated scenarios (thin orange lines) + base forecast (blue)
  - Panel 3: 10th/90th percentile of scenario fan (shaded) + actual prices
- **Purpose:** visual sanity check that scenarios are not wildly miscalibrated in shape

### Plot 4: Coverage plot

- **X-axis:** nominal coverage level (10%, 20%, ..., 90%)
- **Y-axis:** actual fraction of spike hours covered by scenario fan at that level
- **Methodology:** for each nominal level p, define "covered" as: max(P[s, h] for s in 1..N) > actual_price[h]
  for at least p×N scenarios
- **Diagonal:** perfect coverage line
- **Purpose:** confirm scenario fan is neither too narrow (under-coverage) nor too wide

### Plot 5: Spike magnitude distribution

- **X-axis:** price (EUR/MWh), range [50, 1000]
- **Y-axis:** density (log scale)
- **Lines:**
  - Empirical histogram of actual spike prices (post-2019)
  - Fitted log-normal distribution (mu, sigma from §5.2 Step 3)
  - Histogram of sampled scenario spike prices (from N=20 scenarios × 365 test days)
- **Purpose:** verify that sampled magnitudes match empirical distribution, especially in the tail

---

## 7. Dispatch integration

The spike probability and scenario fan feed the dispatch optimizer via one of three mechanisms:

### Option A: CVaR extension (RECOMMENDED)

**Mechanism:** Extend the HiGHS MIP objective from pure mean-PnL to a mean-CVaR combination:

```
maximize: (1 - λ) × E[PnL(scenario)] + λ × CVaR_α(PnL)
```

where:
- `CVaR_α(PnL)` = expected PnL in the worst `(1-α)` fraction of scenarios (e.g., α=0.9 → average PnL in worst 10% of scenarios)
- `λ` ∈ [0, 1]: risk-aversion parameter. λ=0 → pure mean (Task 003 result). λ=1 → pure CVaR.

**Why this breaks mean-price equivalence (as required):**
Task 003 proved that non-anticipative stochastic MIP with linear PnL collapses to mean-price
optimization. CVaR is a non-linear function of per-scenario PnL. The CVaR term:

```
CVaR_α = V + (1/(1-α)) × E[max(0, -PnL - V)]
```

introduces auxiliary variables `v[s] = max(0, -PnL[s] - V)` that couple scenario PnL values.
This is not linear in the scenario-averaged sense — the coupling creates a genuine stochastic
benefit.

**MIP formulation:** The CVaR extension adds O(S) auxiliary variables and O(S) constraints to the
existing `VectorizedBatteryOptimizer`. For S=20, H=24: 20 auxiliary variables + 20 constraints.
Solve time increase: negligible (<5%).

**Implementation reference:**
- Add `use_cvar=True`, `cvar_alpha=0.9`, `lambda_risk=0.2` to `BatterySpec` or optimizer config.
- Auxiliary variable `u[s]` = max(0, VaR - PnL[s]) per scenario s.
- `VaR` = scalar variable.
- CVaR linear reformulation:
  ```
  CVaR = VaR - (1/(1-alpha)) × (1/S) × sum_s(u[s])
  Objective += lambda × CVaR
  u[s] >= VaR - pnl[s]  for all s
  u[s] >= 0             for all s
  ```

**λ tuning approach:**
1. Run walk-forward backtest (2023-2024 test period) for λ ∈ {0, 0.05, 0.1, 0.2, 0.5}.
2. Measure: mean PnL capture, worst-decile PnL (CVaR proxy), and maximum drawdown over 30-day
   windows.
3. Select λ that maximizes worst-decile PnL while maintaining mean PnL ≥ 88% of baseline.
4. Expected result: λ ≈ 0.1–0.2 provides best tail protection without sacrificing mean performance.

### Option B: Scenario-weighted MIP with non-linear objective

**Mechanism:** Same as full stochastic MIP from Task 003 (S scenarios, shared decisions), but
with a non-linear objective (mean + standard deviation penalty):

```
maximize: E[PnL] - λ × std(PnL across scenarios)
```

**Feasibility:** Variance is a quadratic function of scenario PnL — requires a QMIP solver.
HiGHS supports QMIP but performance degrades for large S. Not recommended for S > 10.
CVaR (Option A) achieves similar tail protection with a linear reformulation — strictly preferred.

### Option C: Greedy threshold adjustment (simplest, no optimizer change)

**Mechanism:** Modify the charging decision in `SimpleBatterySimulator` to avoid charging when
P(spike) is high (i.e., when the model predicts a spike, do not charge, because the charge
would be used at a high-cost hour):

```python
# Adjusted charge threshold
effective_threshold = base_threshold + delta × mean(p_spike[h] for h in candidate_hours)
```

This is a heuristic, not a principled extension. It does not require MIP changes. Its advantage
is zero implementation cost; its disadvantage is it cannot jointly optimize all H hours.

**Recommended for:** ablation study to quantify the value of spike probability information before
investing in Option A.

### Recommendation summary

| Option | Expected PnL lift | Implementation effort | Theoretical soundness |
|--------|------------------|-----------------------|----------------------|
| A (CVaR MIP) | +2 to +5% PnL capture | Medium (2–3 days) | High — linear reformulation, no approximation |
| B (Variance MIP) | Similar to A | High (QMIP complexity) | Medium — quadratic reformulation |
| C (Greedy threshold) | +0.5 to +2% | Low (< 1 day) | Low — heuristic |

**Proceed with Option C first as ablation, then Option A as main implementation.**

---

## 8. Implementation roadmap (for a future subagent)

The following steps are sized for individual subagent tasks, each completable without asking
questions:

**Task 006 (prerequisite): Spike classifier implementation**
- File: `src/energy_trading/forecast/models/spike_classifier.py`
- Class: `SpikeClassifier` implementing `predict(df) -> SpikeClassifierResult` with fields
  `p_spike: np.ndarray`, `p_neg: np.ndarray`, `metadata: dict`
- Training: `fit(df, label_col='is_spike')` with internal expanding-window CV
- Test file: `tests/test_spike_classifier.py` — 15 tests minimum (Brier score < 0.08 on 2023 test set)
- Evaluation: produce calibration plots 1 and 2 from §6

**Task 007: Scenario generator implementation**
- File: `src/energy_trading/forecast/scenario_generator.py`
- Class: `SpikeScenarioGenerator` with `generate(p_spike, p_base, n_scenarios) -> np.ndarray`
  returning shape `(n_scenarios, H)` price trajectories
- Test: scenario fan coverage test (§6 Plot 4) on 2023-2024 data
- Produce plots 3, 4, 5 from §6

**Task 008: CVaR optimizer extension**
- File: extend `src/energy_trading/optimization/nonanticipative_stochastic_optimizer.py`
- Add `use_cvar=True`, `cvar_alpha`, `lambda_risk` parameters
- Test: `test_cvar_extension.py` — verify λ=0 recovers mean-price result (Task 003), λ=1
  minimizes worst-case scenario PnL
- Benchmark: walk-forward PnL on 2023-2024 with λ scan

**Task 009: End-to-end evaluation**
- Pipeline: `SpikeClassifier → SpikeScenarioGenerator → CVaR optimizer → PnL evaluation`
- Metric: PnL capture on 2024 test period vs baseline 90.76%
- Expected: +2 to +5% PnL capture at λ ≈ 0.1

---

## 9. Key calibration requirements and failure modes

**Requirement 1 — No look-ahead leakage.** All classifier features must use only information
available at 12:00 CET on the day before the target hours. The price_lag_1h feature from §2.3
has a Brier score of 0.042 in-sample but is NOT available for day-ahead production. Day-ahead
safe features will yield a higher Brier score (estimate: 0.055–0.070). Verify by checking that
the feature matrix for hour h contains no observations from after 12:00 CET on day D-1.

**Requirement 2 — Coverage calibration.** The scenario fan must cover at least 88% of actual
spike hours when N=20 scenarios are used. Failure mode: if beta (Markov persistence) is
underestimated, scenarios will not generate enough consecutive spike blocks, and tail hours will
be systematically uncovered.

**Requirement 3 — Mean preservation.** Mean of generated scenarios must match P_base within
±10 EUR/MWh per hour. Failure mode: if spike magnitude sampling draws from a heavy-tailed
distribution unconstrained, a small number of extreme samples can inflate the mean by 50–100
EUR/MWh, distorting dispatch.

**Requirement 4 — CVaR monotonicity in λ.** As λ increases from 0 to 1, mean PnL must decrease
monotonically (risk-aversion cost) while worst-decile PnL must increase monotonically (tail
protection). If CVaR implementation is wrong, both could move in the same direction. Verify via
unit test.

**Requirement 5 — Regime robustness.** The classifier trained on 2019-2022 may underestimate
spike probability in 2024 (4.39% stress rate, highest since 2022) and in 2025 (8% negative rate).
Use a rolling retrain window of 365 days to keep the classifier current. Alert if out-of-sample
Brier score exceeds 2× in-sample value.
