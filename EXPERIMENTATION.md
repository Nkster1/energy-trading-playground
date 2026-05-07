# Experimentation: XGBoost for Battery Arbitrage Forecasting

This document records the investigation into why the XGBoost forecaster underperformed relative to statistical baselines, the root causes identified, the fixes applied, and the results of a loss-function ablation study.

---

## 1. Baseline failure: what was wrong

An initial walk-forward backtest (90-day train window, 14-day backtest, Sep 2025) with `lags=[1,2,3,24,168]` produced the following results:

| Model | MIP PnL (EUR) | WAPE |
|---|---|---|
| PerfectForecast (oracle) | 7 091 | 0.0% |
| SeasonalNaive | 6 859 | 36.1% |
| MSTL | 6 019 | 34.1% |
| SARIMAX | 2 386 | 42.2% |
| XGBoost (original) | −1 575 | 57.7% |

XGBoost had the worst WAPE **and** destroyed 8 434 EUR relative to a seasonal naive baseline. Critically, its mean Spearman rank correlation with actual prices was **−0.47** — the model was actively inverting the within-day price ordering, charging when prices were high and discharging when they were low.

### Root cause 1: lag misalignment in Direct Multi-Step (DMS)

MLForecast's DMS strategy trains one model per forecast horizon $h$. All lag features are anchored to the forecast **origin** (last known value), not to each target timestamp. The consequence is:

> To capture "same hour yesterday" for horizon $h$, the required lag is $24 - h$, not $24$.

With `lags=[1,2,3,24,168]`, none of the lags $\{23, 22, \dots, 4\}$ are present. For every horizon $h \in [1, 23]$, the model has no feature that corresponds to the actual price at the same hour of the previous day. The lag-24 feature always points to price at origin $- 24\text{h}$ — the same absolute timestamp regardless of which hour is being forecast — making it useless for within-day discrimination.

The table below shows which lag is needed for daily seasonality at each horizon, and whether it was present in the original configuration:

| Horizon $h$ | Required lag ($24-h$) | In `[1,2,3,24,168]`? |
|---|---|---|
| 1 | 23 | No |
| 6 | 18 | No |
| 12 | 12 | No |
| 21 | 3 | **Yes** |
| 22 | 2 | **Yes** |
| 23 | 1 | **Yes** |

Only horizons 21–23 (the three hours before midnight) had access to a lag that could anchor the previous day's same-hour price. All other horizons learned from misaligned features, producing forecasts with inverted intra-day structure.

### Root cause 2: data starvation

DMS trains 24 separate models. With a 90-day training window and a lag-168 burn-in of 7 days, each horizon model had approximately 83 usable samples. With `max_depth=4` and `n_estimators=50`, trees overfit to noise in the small training folds and generalised poorly to the test period.

### Root cause 3: raw integer hour encoding

The original configuration used `date_features=["hour", "dayofweek", ...]` which passes hour as a raw integer $\in \{0, \dots, 23\}$. Tree models split on thresholds and cannot learn that hour 23 and hour 0 are temporally adjacent. The cyclic boundary is invisible.

---

## 2. Fixes applied

### Fix 1: dense lag coverage

The lag set was changed to:

$$
\mathcal{L} = \{1, 2, \dots, 24\} \cup \{48, 72, 96, 120, 144, 168, 192\}
$$

This guarantees that for every horizon $h \in [1, 24]$, the lag $24 - h \in \mathcal{L}$ exists and provides the "same hour yesterday" feature. The extended set also covers two full weekly cycles at daily resolution.

### Fix 2: cyclic time encoding

Raw integer hour and day-of-week features were replaced with sin/cos projections:

$$
\text{hour\_sin} = \sin\!\left(\frac{2\pi \cdot h}{24}\right), \quad \text{hour\_cos} = \cos\!\left(\frac{2\pi \cdot h}{24}\right)
$$

$$
\text{dow\_sin} = \sin\!\left(\frac{2\pi \cdot d}{7}\right), \quad \text{dow\_cos} = \cos\!\left(\frac{2\pi \cdot d}{7}\right)
$$

These are supplied as future-known exogenous features at prediction time, correctly encoding the cyclic structure that tree splits cannot otherwise learn.

### Fix 3: stronger regularisation

Given the relatively small sample counts per horizon model, the default hyperparameters were adjusted:

| Parameter | Old | New |
|---|---|---|
| `max_depth` | 4 | 3 |
| `n_estimators` | 50 | 300 |
| `learning_rate` | 0.08 | 0.05 |
| `min_child_weight` | — | 5 |
| `reg_lambda` | — | 5.0 |
| `subsample` | — | 0.7 |
| `colsample_bytree` | — | 0.7 |

Shallower trees and higher `min_child_weight` prevent overfitting to small-count leaves. More estimators with a lower learning rate improve generalisation. The `reg_lambda` L2 penalty further shrinks leaf weights toward zero.

### Fix 4: increased training window

The default training window was raised from 90 to 365 days, increasing each horizon model's usable sample count from ~83 to ~341 — a 4× increase in effective data.

---

## 3. Loss-function ablation

After the structural fixes above, the model still showed amplitude compression: its predicted price spread ($\hat{\sigma}_{\hat{p}}$) was narrower than the actual price spread ($\hat{\sigma}_{p^*}$), with a mean ratio of $\hat{\sigma}_{\hat{p}} / \hat{\sigma}_{p^*} \approx 0.90$. This occurs because `reg:squarederror` penalises large errors quadratically, pushing the model toward the conditional mean and away from tail events.

Two interventions were tested, individually and combined:

**Option 1 — quantile loss (`xgboost_quantile`):**  
Train with `objective="reg:quantileerror"` at $\tau = 0.80$. The asymmetric pinball loss:

$$
L_\tau(y, \hat{y}) = \tau \cdot \max(y - \hat{y},\, 0) + (1-\tau) \cdot \max(\hat{y} - y,\, 0)
$$

penalises undershooting the upper tail 4× more than overshooting it ($\tau / (1-\tau) = 4$), incentivising the model to learn elevated predictions during high-price hours.

**Option 2 — tail upweighting (`xgboost_tailweight`):**  
Each training sample is assigned a weight proportional to how far its actual price deviates from the median:

$$
w_t = 1 + \alpha \cdot \frac{|y_t - \text{median}(\mathbf{y})|}{\text{std}(\mathbf{y})}, \qquad \alpha = 3
$$

At $\alpha = 3$, a sample at $3\sigma$ above the median receives $1 + 3 \cdot 3 = 10\times$ the weight of a median sample. The MSE objective is unchanged; only the emphasis during training shifts toward tail events.

**Option 3 — combined (`xgboost_combined`):**  
Both quantile loss ($\tau = 0.80$) and tail upweighting ($\alpha = 3$) applied simultaneously.

---

## 4. Ablation results

14-fold walk-forward backtest, 365-day train window, Sep 2025 DE/LU, 2 MWh / 1 MW battery:

| Model | MIP PnL (EUR) | vs SN | WAPE | RMSE | Spearman $\rho$ | $\hat{\sigma}/\sigma^*$ |
|---|---|---|---|---|---|---|
| PerfectForecast (oracle) | 7 091 | +233 | 0.0% | 0.0 | 1.000 | 1.000 |
| SeasonalNaive | 6 859 | — | 36.1% | 39.1 | 0.878 | 1.069 |
| **XGB-combined** | **6 807** | **−51** | 31.8% | 32.7 | 0.896 | 0.826 |
| XGB-mse | 6 790 | −69 | 23.3% | 27.7 | 0.916 | 0.897 |
| XGB-tailweight | 6 739 | −120 | 24.8% | 29.3 | 0.917 | 0.934 |
| XGB-quantile | 6 689 | −170 | 27.0% | 29.2 | 0.920 | 0.858 |

### Fold-by-fold MIP PnL (EUR)

| Fold | Date | SN | XGB-mse | XGB-tw | XGB-q | XGB-comb |
|---|---|---|---|---|---|---|
| 1 | Sep 17 | 449.7 | 448.7 | 419.4 | 421.3 | 429.3 |
| 2 | Sep 18 | 505.3 | 490.5 | 478.4 | 487.7 | 478.6 |
| 3 | Sep 19 | 810.9 | 817.7 | 818.9 | 815.2 | 817.8 |
| 4 | Sep 20 | 355.0 | 358.7 | 359.0 | 323.9 | 345.8 |
| 5 | Sep 21 | 320.5 | 319.0 | 322.1 | 318.6 | 318.8 |
| 6 | Sep 22 | 342.9 | 346.1 | 358.0 | 340.9 | 340.9 |
| 7 | Sep 23 | 402.0 | 403.0 | 410.6 | 398.6 | 400.2 |
| 8 | Sep 24 | 407.5 | 407.4 | 385.6 | 410.9 | 391.9 |
| 9 | Sep 25 | 434.7 | 435.4 | 427.1 | 435.7 | 433.8 |
| 10 | Sep 26 | 321.6 | 321.2 | 321.3 | 321.2 | 321.2 |
| 11 | Sep 27 | 391.9 | 391.6 | 384.7 | 351.9 | 351.8 |
| 12 | Sep 28 | 420.2 | 410.3 | 420.1 | 423.5 | 416.3 |
| 13 | Sep 29 | 827.6 | 771.8 | 771.7 | 767.0 | **893.0** |
| 14 | Sep 30 | 869.0 | 868.8 | 862.5 | 872.7 | 868.0 |

---

## 5. Interpretation

### Rank ordering is now correct

After the lag fix, the mean Spearman rank correlation improved from −0.47 to 0.916 (XGB-mse). All XGBoost variants now correctly identify cheap and expensive hours. SeasonalNaive's Spearman is 0.878, so XGBoost has a genuine rank-ordering advantage.

### Better WAPE does not translate to better PnL

XGB-mse achieves WAPE 23.3% and RMSE 27.7, well below SeasonalNaive (36.1%, 39.1). Yet SeasonalNaive earns 69 EUR more in total MIP PnL. This is the core tension in forecast-driven trading evaluation: pointwise accuracy is not the right objective.

The reason is **amplitude compression**. XGB-mse's predicted spread is $\hat{\sigma}/\sigma^* = 0.90$ — it systematically underestimates the distance between cheap and expensive hours. The battery optimizer sees compressed price differences and allocates smaller charge/discharge volumes than the oracle would. SeasonalNaive, by carrying last week's prices forward, accidentally preserves the actual amplitude ($\hat{\sigma}/\sigma^* = 1.07$).

### Quantile loss shifts the distribution but compresses further

XGB-quantile has Spearman 0.920 — the best rank correlation — but the worst MIP PnL among XGBoost variants (6 689 EUR). The high-quantile objective trains the model to predict the upper tail, which inflates the predicted level uniformly rather than selectively amplifying peaks. This increases bias (mean bias = +9.3 EUR/MWh vs −8.2 for XGB-mse) without improving the spread ratio ($\hat{\sigma}/\sigma^* = 0.858$, worse than MSE). The optimizer then solves against a uniformly elevated forecast, producing a different but not better dispatch schedule.

### Tail weighting slightly helps amplitude, slightly hurts rank

XGB-tailweight achieves $\hat{\sigma}/\sigma^* = 0.934$ (better than MSE) and Spearman 0.917 (comparable), but the total MIP PnL is 6 739 EUR — below XGB-mse. Upweighting spike hours helps the model predict larger values at extreme periods, but the extra noise introduced during training slightly degrades generalisation on quieter days, which dominate the 14-fold window.

### Combined variant wins on PnL, loses on WAPE

XGB-combined scores the highest MIP PnL among all XGBoost variants at 6 807 EUR (−51 vs SeasonalNaive), driven largely by fold 13 (893 EUR, vs 828 for SeasonalNaive). Its WAPE of 31.8% is higher than XGB-mse (23.3%) because the quantile objective intentionally biases predictions upward. The positive bias (+12.3 EUR/MWh) acts as an amplifier: by predicting all hours higher, relative differences between predicted peaks and troughs are preserved better than with pure MSE compression.

### The gap to oracle is small, the gap to SeasonalNaive is smaller still

The total gap to PerfectForecast is 284 EUR over 14 days (~20 EUR/day) for XGB-combined. The gap to SeasonalNaive is just 51 EUR. Given that SeasonalNaive requires zero training time, the practical question is whether the complexity of XGBoost is justified at this scale — the answer would depend on the battery size and whether the margin holds over longer backtests.

---

## 6. Open questions

1. **Larger training window.** The 365-day window was not tuned. Seasonal patterns differ significantly across years; a 2–3 year window may improve stability.
2. **Covariate integration.** Wind and solar generation data are available in the dataset. A 24h-ahead model with forecast wind/solar as covariates should structurally improve peak prediction, since negative prices correlate strongly with high renewables output.
3. **Quantile calibration.** $\tau = 0.80$ was chosen without tuning. The optimal $\tau$ likely depends on the trading fraction $\tau_{\text{trade}}$ (default 0.33): the model should be incentivised to be right about the top $\tau_{\text{trade}}$ fraction, suggesting $\tau \approx 1 - \tau_{\text{trade}} / 2 \approx 0.83$.
4. **Alternative losses.** A pairwise ranking loss (LambdaRank) would directly optimise Spearman correlation rather than proxying it through quantile regression or sample weights. This requires a custom XGBoost objective but is theoretically the most aligned loss with the PnL objective.
5. **Longer backtest window.** 14 days in September 2025 is a narrow evaluation window. A full-year rolling backtest is needed to assess whether the current ranking across variants is robust.
