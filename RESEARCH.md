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
e_{s,b,h+1} = e_{s,b,h} + \eta^+_b \, u_{s,b,h} - \frac{v_{s,b,h}}{\eta^-_b} \qquad \forall\, s, b,\, h < H-1
$$

Energy stored equals energy drawn times charge efficiency; energy removed from SOC exceeds energy delivered to the grid by $1/\eta^-$.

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

**Step 2 — simulate charging.** For each $h \in \mathcal{C}$ in priority order, the energy drawn from the grid is:

$$
\Delta u_h = \min\!\left(\bar{P}^+,\; \frac{E - e_h}{\eta^{\text{rt}}}\right)
$$

The SOC update and cost are:

$$
e_{h+1} = e_h + \Delta u_h \cdot \eta^{\text{rt}}, \qquad \text{cost}_h = \Delta u_h \cdot p^*_h
$$

**Step 3 — simulate discharging.** For each $h \in \mathcal{D}$ in priority order:

$$
\Delta v_h = \min\!\left(\bar{P}^-,\; e_h\right)
$$

$$
e_{h+1} = e_h - \Delta v_h, \qquad \text{revenue}_h = \Delta v_h \cdot \eta^{\text{rt}} \cdot p^*_h
$$

**Step 4 — net PnL:**

$$
\Pi^{\text{greedy}} = \sum_{h \in \mathcal{D}} \text{revenue}_h - \sum_{h \in \mathcal{C}} \text{cost}_h
$$

### 3.3 Relationship between the two metrics

| | Greedy PnL | MIP PnL |
|---|---|---|
| Dispatch rule | Threshold on $\hat{p}$ rank | Global MILP on $\hat{p}$ |
| Physical constraints | SOC bounds, power limits, RTE | Full constraint set including mutual exclusion |
| Compute | $O(H \log H)$ | MILP, $O(H \cdot B \cdot S)$ variables |
| Use case | Fast model comparison during development | Realistic economic evaluation |

Both metrics share the key property that **forecast accuracy (MAE, WAPE) is a poor proxy**. What matters is the **rank correlation** between $\hat{p}$ and $p^*$ — specifically whether the model correctly identifies which hours are in the top and bottom $\tau$ fraction. A model with low MAE that confuses morning peaks with mid-day troughs will earn negative PnL despite good pointwise accuracy.

Formally, a sufficient condition for $\Pi^{\text{greedy}} = \Pi^{\text{perfect}}$ is that the ranking induced by $\hat{p}$ is identical to that induced by $p^*$ restricted to $\mathcal{C} \cup \mathcal{D}$. The gap $\Pi^{\text{perfect}} - \Pi^{\text{MIP}}$ measures how much forecast error costs relative to the oracle upper bound.
