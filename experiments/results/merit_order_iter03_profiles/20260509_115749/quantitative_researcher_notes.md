# Quantitative Researcher Notes — Generation Profile Statistics (Iter 3)

**Date:** 2026-05-09
**Dataset:** DE_LU post-2019 hourly generation data.
**Plants analysed:** gen_solar, gen_wind_onshore, gen_wind_offshore, gen_hydro_run_of_river, gen_biomass, gen_waste, gen_other_renewable, gen_geothermal, gen_fossil_gas

---

## 1. Seasonal Patterns (year × week-of-year)

### Solar (`gen_solar`)
Solar is the most obviously seasonal plant. Peak generation occurs in summer
(weeks 20–35), with near-zero generation in December–January nights. The
heatmap clearly shows a parabolic arch from week 1 to week 53. Year-on-year
mean generation is **growing** as capacity additions (capacity tripled
2015–2025 per iter 1) push absolute MW output higher. IQR spread trend:
+6211 MW/year — spread is widening as more solar creates more
weather-driven variability.

**Key feature implications:**
- Cyclic month encoding (sin/cos month) is essential — captures the arch.
- Cyclic week-of-year encoding adds finer granularity.
- Capacity (cap_solar) as an input feature accounts for the secular growth trend.
- Rolling-28-day mean of gen_solar / cap_solar as lag feature to track "recent
  typical utilisation" (cloud-regime persistence).

### Wind Onshore (`gen_wind_onshore`)
Wind shows **weak seasonal variation** — slightly higher in winter (weeks 1–10
and 45–53) than summer, but the difference is modest. The dominant structure
is **synoptic-scale variability** (storm systems lasting 3–7 days), not annual
cycles. IQR spread trend: +784 MW/year. Intraday peak at
hour 20:00 (51,044 MW mean).

**Key feature implications:**
- Cyclic month is less informative than for solar; still useful but weaker.
- Lag-24h and lag-168h (same hour yesterday / last week) capture regime
  persistence — wind is autocorrelated over ~36–72h synoptic windows.
- Rolling-72h mean more useful than rolling-7-day for capturing wind fronts.
- **No** capacity correction needed as a hard target; utilisation rate is
  reasonably stationary for wind.

### Wind Offshore (`gen_wind_offshore`)
Similar seasonal pattern to onshore but **stronger winter bias** (North Sea is
windier in winter). Offshore capacity has grown fastest (181% over 2015–2025),
so absolute generation trend is upward. IQR trend: +72 MW/year.
Intraday peak at hour 19:00 (11,889 MW mean).

**Key feature implications:**
- Same feature set as wind_onshore, but offshore may benefit from heavier
  weighting of the lag-48/72h features (synoptic events propagate over water
  more coherently).
- Treat onshore and offshore as **correlated** targets in iter 5 (joint
  residuals will be correlated, relevant for scenario sampling in iter 11).

---

## 2. Widening Spreads — Signs of Growing Variability

| Plant | IQR trend (MW/year) | Interpretation |
|---|---|---|
| gen_solar | +6211 MW/year | Growing capacity → more absolute variability |
| gen_wind_onshore | +784 MW/year | Capacity growth + weather volatility |
| gen_wind_offshore | +72 MW/year | Fastest-growing; widening spread expected |
| gen_fossil_gas | +441 MW/year | Gas fills residual load — spread tracks renewables |

A widening IQR in renewables is a modelling challenge: older training data has
narrower spread, causing under-forecast of variance in newer periods.
**Rolling training windows (≤ 365 days) are mandatory.** This finding strengthens
the iter 2 recommendation.

---

## 3. Dominant Intraday Patterns

| Plant | Peak hour (UTC) | Peak mean MW | Min hour | Min mean MW | Pattern type |
|---|---|---|---|---|---|
| gen_solar | 11:00 | 79,895 | 00–04 | ~0 | Strong double-sided daily cycle |
| gen_wind_onshore | 20:00 | 51,044 | — | — | Weak intraday cycle (synoptic dominates) |
| gen_wind_offshore | 19:00 | 11,889 | — | — | Even weaker intraday cycle |
| gen_fossil_gas | 17:00 | 30,744 | 01:00 | 21,263 | Clear daily ramp (residual load) |

**Solar:** The peak at hour ~11–13 UTC corresponds to solar noon in Central Europe
(UTC+1/+2 for CET/CEST). A hard day/night binary feature (sunrise/sunset based on
day-of-year) is highly informative; cyclic hour encoding alone is less sharp.

**Wind:** The intraday variation is small. The main source of forecast error is
day-to-day, not hour-to-hour. This means lag-24h is more important than the cyclic
hour feature.

**Fossil gas:** The intraday peak at hour 17:00 UTC reflects the
morning demand ramp — gas plants ramp up as industrial and residential demand rises.
The valley at 01:00 UTC is the overnight nadir. This pattern mirrors
residual load (demand minus solar/wind).

---

## 4. Feature Engineering Recommendations for Ridge Forecaster (Iter 4)

This section is the primary deliverable for iter 4. The Ridge forecaster for solar
utilisation rate (`gen_solar / cap_solar`) should use the following feature set:

### Mandatory features (informed by profile analysis)
1. **Cyclic hour encoding:** `sin(2π · hour / 24)`, `cos(2π · hour / 24)` — captures
   the sharp solar daily cycle. Use BOTH sin and cos to handle phase correctly.
2. **Cyclic day-of-year encoding:** `sin(2π · doy / 365)`, `cos(2π · doy / 365)` —
   captures the strong seasonal arch. Week-of-year would also work; day-of-year is
   more granular.
3. **Lag-24h target:** `gen_solar(t-24) / cap_solar(t-24)` — solar utilisation is
   autocorrelated at the same hour yesterday (weather regime persistence).
4. **Lag-168h target:** `gen_solar(t-168) / cap_solar(t-168)` — same hour, same day
   last week. Captures weekly weather regime structure.
5. **Rolling-7-day mean of utilisation rate:** Smoothed recent level. The widening
   IQR analysis shows that recent conditions (last 7 days) are more informative than
   older history — the rolling mean compresses this into a single feature.

### Secondary features (add if primary features leave systematic residuals)
6. **Rolling-28-day std of utilisation rate:** Captures current variability regime
   (cloudy vs sunny period). Solar variability is regime-persistent (multi-week
   cloud/clear cycles).
7. **Day-of-week cyclic encoding:** `sin(2π · dow / 7)`, `cos(2π · dow / 7)` —
   weak effect for solar (weekend vs weekday has minimal impact on solar generation),
   but relevant for demand.
8. **Solar elevation proxy:** `max(0, sin(2π · (hour - 6) / 12))` for hours 6–18,
   else 0. Approximates solar angle without geolocation data.

### Features to AVOID for solar
- Raw lag-48h or lag-72h (solar is dominated by the 24h cycle; adding 48/72h lags
  increases collinearity without improving fit after 24h is included).
- Absolute generation levels (use utilisation rate; avoids capacity-growth confound).
- Price as a feature (endogenous; creates circular forecasting).

### For wind forecasters (iter 5), adjust as follows
- Drop solar elevation proxy; use lag-48h and lag-72h instead of lag-24h only
  (synoptic wind fronts are slower-moving than the 24h solar cycle).
- Consider `rolling_72h_mean` instead of rolling-7-day (wind regimes change faster).
- Cyclic hour encoding is less important; cyclic month is more important for offshore.

---

## 5. Implications for Merit-Order Curve (Iter 8)

The generation profile analysis confirms that the dominant sources of intraday and
seasonal price variation flow through:
1. **Solar** (strong seasonal + intraday pattern → strong price impact at midday in summer)
2. **Wind** (weaker seasonal, strong synoptic variability → dominant overnight and
   winter price driver)
3. **Fossil gas** (residual-load dependent → well-characterised intraday pattern)

For the supply stack in iter 8, these profiles provide priors:
- Solar generation is near-zero at hours 0–5 and 21–23 (all seasons) — safe to use 0 as
  a lower bound in the supply stack at night.
- Wind generation has a non-trivial minimum (~5–10% of capacity) at most hours — do not
  assume zero wind in the supply stack even at peak demand hours.
- Gas ramp pattern means gas is structurally the marginal plant in hours 7–10 and 17–20 UTC;
  the supply stack calibration should respect this intraday structure.