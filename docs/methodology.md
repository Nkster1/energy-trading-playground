# Research Notes: Battery Arbitrage Formulations

This document covers the mathematical foundations of the three core components: the battery asset model, the MIP dispatch optimizer, and the two evaluation metrics (greedy PnL and MIP PnL).

---

## 1. Battery model

A battery asset is described by the following parameters:

| Symbol | Field | Description |
|---|---|---|
| $E$ | `capacity_mwh` | Usable energy capacity (MWh) |
| $\bar{P}^+$ | `max_charge_power_mw` | Maximum charge rate (MW) |
| $\bar{P}^-$ | `max_discharge_power_mw` | Maximum discharge rate (MW) |
| $\eta^+$ | `eff_charge` | One-way charge efficiency $\in (0,1]$ |
| $\eta^-$ | `eff_discharge` | One-way discharge efficiency $\in (0,1]$ |
| $E_0$ | `initial_soc_mwh` | State of charge at $h=0$ (MWh) |
| $E_{\min}$ | `min_soc_mwh` | Minimum allowed SOC (MWh) |
| $E_{\max}$ | `max_soc_mwh` | Maximum allowed SOC (MWh) |
| $c_d$ | `degradation_cost_per_mwh` | Degradation cost (EUR/MWh cycled) |

The **round-trip efficiency** is $\eta^{\text{rt}} = \eta^+ \cdot \eta^-$. For a 90% round-trip battery split equally across both legs, $\eta^+ = \eta^- = \sqrt{0.9} \approx 0.949$.

---

## 2. MIP battery optimizer

### 2.1 Decision variables

For scenario $s$, battery $b$, and hour $h \in \{0, \dots, H-1\}$:

$$
e_{s,b,h} \in [E_{\min},\, E_{\max}] \quad \text{(state of charge, MWh)}
$$

$$
u_{s,b,h} \in [0,\, \bar{P}^+] \quad \text{(charge power, MW)}
$$

$$
v_{s,b,h} \in [0,\, \bar{P}^-] \quad \text{(discharge power, MW)}
$$

$$
\delta_{s,b,h} \in \{0, 1\} \quad \text{(mode indicator: 1 = charging)}
$$

### 2.2 Objective

Maximize expected revenue net of degradation costs across all scenarios and batteries:

$$
\max \quad \frac{1}{S} \sum_{s=1}^{S} \sum_{b=1}^{B} \sum_{h=0}^{H-1} \left[ \hat{p}_{s,h} \bigl(v_{s,b,h} - u_{s,b,h}\bigr) - c_{d,b}\bigl(u_{s,b,h} + v_{s,b,h}\bigr) \right]
$$

where $\hat{p}_{s,h}$ is the **forecasted** price for scenario $s$ at hour $h$. In the single-scenario deterministic case ($S=1$), the $1/S$ factor drops out.

### 2.3 Constraints

**Initial SOC:**

$$
e_{s,b,0} = E_{0,b} \qquad \forall\, s, b
$$

**Flow balance** (energy conservation with efficiency losses):

$$
e_{s,b,h+1} = e_{s,b,h} + \eta^+_b \, u_{s,b,h} - \frac{v_{s,b,h}}{\eta^-_b} \qquad \forall\, s, b,\, h \in \{0, \dots, H-1\}
$$

Energy stored equals energy drawn times charge efficiency; energy removed from SOC exceeds energy delivered to the grid by $1/\eta^-$. The balance runs over every hour including the last, so $e_{s,b,H}$ is the state after the horizon. Without the last-hour balance the final hour's discharge is free energy.

**Terminal SOC** (default `energy_neutral=True`):

$$
e_{s,b,H} \geq E_{0,b} \qquad \forall\, s, b
$$

Without it the optimizer sells whatever the battery holds at the start and books it as profit.

**SOC bounds:**

$$
E_{\min,b} \leq e_{s,b,h} \leq E_{\max,b} \qquad \forall\, s, b, h
$$

**Power limits:**

$$
0 \leq u_{s,b,h} \leq \bar{P}^+_b, \qquad 0 \leq v_{s,b,h} \leq \bar{P}^-_b \qquad \forall\, s, b, h
$$

**Mutual exclusion** (Big-M formulation, prevents simultaneous charge and discharge):

$$
u_{s,b,h} \leq M \cdot \delta_{s,b,h} \qquad \forall\, s, b, h
$$

$$
v_{s,b,h} \leq M \cdot (1 - \delta_{s,b,h}) \qquad \forall\, s, b, h
$$

where $M = 2 \cdot \max_b \max(\bar{P}^+_b, \bar{P}^-_b)$ is a valid Big-M constant.

The problem is a **Mixed-Integer Linear Program (MILP)** due to the binary $\delta$ variables. It is solved with HiGHS via PyOptInterface.

---

## 3. Evaluation metrics

Both metrics share the same structure: a forecast $\hat{p}$ determines *when* to act, actual prices $p^*$ determine *what the action earns*.

### 3.1 MIP PnL (primary metric)

The optimizer is run on the **forecast** $\hat{p}$, producing a schedule $(u^*_{h}, v^*_{h})$. That schedule is then repriced against **actual** prices $p^*$:

$$
\Pi^{\text{MIP}} = \sum_{h=0}^{H-1} p^*_h \bigl(v^*_h - u^*_h\bigr) - c_d \sum_{h=0}^{H-1} \bigl(u^*_h + v^*_h\bigr)
$$

The optimizer maximises $\hat{p}$-based revenue subject to all physical constraints. The realized PnL $\Pi^{\text{MIP}}$ can differ from the optimizer's objective value $\sum_h \hat{p}_h(v^*_h - u^*_h)$ whenever the forecast is wrong. A perfect forecast ($\hat{p} = p^*$) achieves the global optimum of $\Pi^{\text{MIP}}$; a poor forecast that inverts peak/trough ordering can produce negative PnL even when the battery is physically active.

### 3.2 Greedy PnL (fast diagnostic metric)

A simpler threshold-based strategy that avoids solving a MIP:

**Step 1 — select hours.** Let $\tau \in (0, 0.5)$ be the trading fraction (default $\tau = 0.33$). Define:

$$
\mathcal{C} = \text{bottom-}\tau\text{ hours of } \hat{p} \quad \text{(charge hours)}
$$

$$
\mathcal{D} = \text{top-}\tau\text{ hours of } \hat{p} \quad \text{(discharge hours)}
$$

Hours within each set are sorted by predicted price (ascending for $\mathcal{C}$, descending for $\mathcal{D}$) so the cheapest charge opportunities and most expensive discharge opportunities are exercised first.

Only the first $\lceil \tau H \rceil$ hours of each set are kept. Hours in both sets are dropped, and so are charge hours after the last discharge hour, since that energy could not be sold within the window.

**Step 2 — simulate in time order.** Starting from $e_0 = E_{\min}$, walk through $h = 0, \dots, H-1$. In a charge hour the energy drawn from the grid is

$$
\Delta u_h = \min\!\left(\bar{P}^+,\; \frac{E_{\max} - e_h}{\eta^+}\right), \qquad e_{h+1} = e_h + \eta^+ \Delta u_h, \qquad \text{cost}_h = \Delta u_h \, p^*_h
$$

In a discharge hour the energy taken from storage is

$$
\Delta s_h = \min\!\left(\frac{\bar{P}^-}{\eta^-},\; e_h - E_{\min}\right), \qquad e_{h+1} = e_h - \Delta s_h, \qquad \text{revenue}_h = \eta^- \Delta s_h \, p^*_h
$$

Energy can only be sold after it has been bought, and each leg loses its own efficiency once. (Before 2026-12-05 the simulator ran all charge hours before all discharge hours regardless of time and applied $\eta^{\text{rt}}$ on both legs.)

**Step 3 — net PnL:**

$$
\Pi^{\text{greedy}} = \sum_{h \in \mathcal{D}} \text{revenue}_h - \sum_{h \in \mathcal{C}} \text{cost}_h
$$

### 3.3 Relationship between the two metrics

| | Greedy PnL | MIP PnL |
|---|---|---|
| Dispatch rule | Threshold on $\hat{p}$ rank | Global MILP on $\hat{p}$ |
| Physical constraints | SOC bounds, power limits, RTE | Full constraint set including mutual exclusion |
| Compute | $O(H \log H)$ | MILP, $O(H \cdot B \cdot S)$ variables |
| Use case | Quick diagnostic only: on the benchmark it captures about 54% of oracle PnL against about 89% for the MILP with the same forecast | Primary metric (`docs/benchmark.md`) |

Both metrics share the key property that **forecast accuracy (MAE, WAPE) is a poor proxy**. What matters is the **rank correlation** between $\hat{p}$ and $p^*$ — specifically whether the model correctly identifies which hours are in the top and bottom $\tau$ fraction. A model with low MAE that confuses morning peaks with mid-day troughs will earn negative PnL despite good pointwise accuracy.

Formally, a sufficient condition for $\Pi^{\text{greedy}} = \Pi^{\text{perfect}}$ is that the ranking induced by $\hat{p}$ is identical to that induced by $p^*$ restricted to $\mathcal{C} \cup \mathcal{D}$. The gap $\Pi^{\text{perfect}} - \Pi^{\text{MIP}}$ measures how much forecast error costs relative to the oracle upper bound.

---

## 4. Causal price model and the merit-order stack

### 4.1 Residual demand

European day-ahead prices are set by the marginal cost of the last plant dispatched to meet demand. The key input is **residual demand**: demand that must be met by dispatchable (non-renewable) plants.

$$
rd_t = \text{demand}_t - \sum_{\text{RENEWABLES}} \text{gen}_{i,t} - \text{net\_import}_t
$$

where RENEWABLES includes solar, wind onshore, wind offshore, run-of-river hydro, biomass, and other uncensored sources. Net import is positive when DE/LU imports from neighbours.

### 4.2 Merit-order price synthesis

The supply stack is ordered by marginal cost (EUR/MWh): renewables ≈ 0, lignite ~15, hard coal ~25, gas ~50–80, oil ~100+. The day-ahead price equals the marginal cost of the last plant needed to fill residual demand.

In practice, the full plant-level stack is hard to calibrate (fuel spot prices change daily, plant outages are not always public). An empirical alternative is to fit the residual-demand-to-price function directly from historical data:

$$
\hat{p}_t = g(rd_t, \text{quarter}_t)
$$

where $g$ is a piecewise-constant function: residual demand is binned into 20 equal-frequency quantile buckets, and the median price within each bucket is used as the prediction. Separate curves are fitted per calendar quarter (Q1–Q4) to capture time-varying merit order (gas prices, CO2 permit costs, seasonal hydro availability). This **QuarterConditionedResidualPriceCurve** achieves 26.0% WAPE — matching the full physics-based supply stack at a fraction of the complexity.

### 4.3 Key motivation: a dynamic price curve for scenario analysis

The merit-order stack enables a *dynamic price curve driven directly by physical inputs*. Each scenario in a stochastic dispatch is a joint draw of (generation per plant type, demand); a piecewise-linear cost function maps the supply/demand gap to a price for that scenario.

This makes the model directly extensible in two ways that a black-box regression on price cannot match:

**Sensitivity analysis.** Any physical input can be shocked: what if solar generation is 30% lower than forecast due to unexpected cloud cover? What if there is an unexpected demand spike of 5 GW in a cold snap? What if a 2 GW gas plant goes offline for maintenance? Each scenario produces a distinct price path via the merit-order function, and the optimizer hedges dispatch decisions across all scenarios jointly.

**Causal interpretability.** Unlike a regression on price, the merit-order stack makes the *mechanism* explicit. Forecast errors can be attributed to a specific cause (e.g., "wind underestimate → 3 GW higher residual demand → moved into the gas segment of the stack → €15/MWh price underestimate"). This attribution is impossible with direct price models.

Calibrating the full stack requires better marginal-cost data (gas spot prices, CO2 allowances, plant-level availability). Once calibrated, it enables a direct stochastic dispatch loop: for each scenario s, run `price_s = merit_order(demand_s, gen_s)`, then solve the non-anticipative MIP across all s jointly. This is the long-term target of the `nwp_causal_pipeline` research direction.

---

## 5. Stochastic formulation

### 5.1 Full non-anticipativity

In a stochastic program with $S$ price scenarios, the first-stage decisions (charge/discharge schedule before uncertainty resolves) must be identical across all scenarios. The correct non-anticipativity constraint is:

$$
u_{s,b,h} = u_{0,b,h}, \quad v_{s,b,h} = v_{0,b,h} \qquad \forall\, s, b, h
$$

where scenario $s=0$ is the reference scenario. All scenarios share the same physical schedule.

**Theorem (linear PnL equivalence):** For a linear PnL objective (no CVaR), full non-anticipativity over $S$ price scenarios is *exactly equivalent* to solving the deterministic problem on the mean price $\bar{p}_h = \frac{1}{S}\sum_s p_{s,h}$. The difference in realized PnL is identically zero regardless of the scenario distribution. This was verified empirically (0.000000 EUR difference across multiple test windows).

**Implication:** generating price scenarios only adds value when combined with a non-linear objective that treats upside and downside asymmetrically.

### 5.2 CVaR extension

**Conditional Value at Risk (CVaR)** at confidence level $\alpha \in (0,1)$ is the expected PnL in the worst $(1-\alpha)$ fraction of scenarios. The CVaR-augmented objective:

$$
\max \quad \mathbb{E}[\Pi] - \lambda \cdot \text{CVaR}_\alpha(-\Pi), \qquad \lambda \in [0, 1],\; \alpha \in (0, 1)
$$

breaks the mean-price equivalence because it penalises bad-tail scenarios more than good-tail scenarios. As a linear program, with PnL $\Pi_s$ in scenario $s$:

$$
\max \; \frac{1}{S}\sum_s \Pi_s + \lambda \Bigl(\zeta - \frac{1}{(1-\alpha) S} \sum_s \phi_s\Bigr), \qquad \phi_s \geq \zeta - \Pi_s, \quad \phi_s \geq 0
$$

where $\zeta$ is the value-at-risk of PnL. The bracket is the mean PnL of the worst $(1-\alpha)$ share of scenarios. Before 2026-12-05 the code subtracted $\lambda\zeta$ instead of adding it, which left $\zeta$ unbounded and produced a do-nothing schedule for every $\lambda > 0$. For $\lambda > 0$, the optimizer accepts a lower mean PnL in exchange for a better worst-case outcome. For $\lambda = 0$ the formula reduces to the deterministic mean-price case (correctness check).

**When CVaR adds practical value:** (a) the price distribution has fat tails (spike-driven markets do); (b) the scenario distribution is well-calibrated to the true price distribution; (c) the penalty parameter $\lambda$ is tuned to the operator's risk tolerance.

**Status:** the earlier CVaR ablation ran on the broken optimizer and is void. The ablation $\lambda \in \{0.1, 0.5, 2\}$, $\alpha = 0.9$, against deterministic dispatch has not yet been run on the day-ahead benchmark.

### 5.3 Scenario structure for the merit-order stack

Each scenario $s$ is a joint draw from the forecast distribution of all physical inputs:

$$
s = \bigl(\text{gen\_solar}_s,\; \text{gen\_wind\_onshore}_s,\; \text{gen\_wind\_offshore}_s,\; \text{demand}_s,\; \text{marginal\_costs}_s\bigr)
$$

The merit-order function maps each scenario to a price path: $\text{price}_{s,h} = f(rd_{s,h}, \text{quarter}_h)$. The non-anticipative stochastic MIP then optimises dispatch across all scenario price paths jointly, respecting the shared first-stage constraint.

---

## 6. Forecast evaluation hierarchy

When evaluating forecasters for battery dispatch, metrics matter in the following order:

| Metric | Relevance to PnL | Why |
|---|---|---|
| Spearman $\rho$ (rank correlation) | High | Directly measures whether model correctly orders hours by price level |
| WAPE / MAE | Medium | Captures level error; less relevant than ordering |
| RMSE | Low | Penalises outliers quadratically; spike hours are signal, not noise |

**Key insight from the causal direction:** even 27% WAPE on price synthesis (a seemingly good number) produces only 21% PnL capture in end-to-end dispatch. The reason is that the synthesis errors are correlated with the dispatch decision: residual demand prediction errors are largest precisely during the spike hours that determine most of the PnL. Pointwise accuracy on median-price hours contributes almost nothing to trading performance.

The correct evaluation loop is: fit forecaster → run MIP/greedy dispatch → compare realized PnL vs locked baseline. WAPE/RMSE are useful development diagnostics but should never be the final criterion for model selection.
