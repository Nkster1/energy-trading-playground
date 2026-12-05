# Direction: True Stochastic MIP (First-Stage Variable Sharing)

**Status:** [ongoing]  
**Priority:** 3  
**iteration_count:** 2  
**max_iterations:** 3  
**Goal:** Implement full non-anticipativity across all hours — a single shared dispatch schedule that maximises expected PnL across all scenarios simultaneously.

---

## Motivation

The current optimizer runs independently on each scenario — every scenario gets its own
charge/discharge schedule. This is **not** a stochastic program; it's just a deterministic
optimizer run S times. The averaged objective means each scenario can take a completely different
action at every hour — physically impossible for one battery.

### Primary formulation: full non-anticipativity (all hours)

The simplest correct model for a battery that commits a full dispatch schedule before observing
prices: every decision variable is shared across **all hours and all scenarios**:

```
charge[s, b, h]    == charge[0, b, h]    for all s > 0, all b, all h
discharge[s, b, h] == discharge[0, b, h] for all s > 0, all b, all h
indicator[s, b, h] == indicator[0, b, h] for all s > 0, all b, all h
```

This collapses scenarios into a single shared schedule. The MIP objective is:

    max  (1/S) * sum_s  sum_h  price[s,h] * (discharge[h] - charge[h])

**This is NOT equivalent to optimising on the scenario-mean price trajectory when scenarios
are asymmetric.** With a fat-tailed downside (e.g. negative price spikes more common than
equivalent upside), the scenario-weighted objective implicitly penalises charging in hours with
high downside risk more than the mean price would suggest. This asymmetry is the primary source
of value in the stochastic formulation — do not pre-aggregate scenarios to their mean.

The constraint structure (SOC, mutual exclusion, power limits) remains unchanged. This
eliminates the "which recourse scenario to execute" problem — there is only one schedule.

This is the target for iteration 2.

### Why this is better than the current h=0-only formulation

The h=0-only fix (iteration 1) is internally inconsistent: it forces the first decision to
hedge, but then allows each scenario to diverge completely from hour 1 onwards. In a backtest
this creates the "recourse selection" problem — which scenario's hours 1–37 do you execute?
Full non-anticipativity removes this ambiguity.

### Advanced alternative: scenario tree (theoretical, not the current focus)

A richer formulation allows decisions to adapt as uncertainty resolves. A scenario tree
partitions scenarios into groups that share decisions up to a branching point, then diverge:

- Hours 0..k: all scenarios share the same decision (non-anticipative)
- At hour k+1: scenarios split into branches; each branch has its own recourse schedule

This captures the value of information — if by hour k you know which price regime is
materialising, you can act differently. For a 38h horizon with S=20 scenarios and k=6,
this creates a tree with ~3 branches, each with ~7 scenarios.

**This is a significantly more complex formulation** (requires scenario clustering,
branching logic, and branch-specific variables) and is a theoretical research direction
only. It is not the focus of the current workstream. Flag it as a future direction after
the full non-anticipativity formulation is validated.

---

## Research Questions

1. ~~How does the current BatteryOptimizer structure scenarios?~~ — answered in iteration 1: fully independent.
2. ~~What is the correct PyOptInterface formulation for linking first-stage variables?~~ — answered: equality constraints per (s, b, h).
3. **Does full non-anticipativity produce a meaningfully different schedule than optimising on mean-price?** Theoretically yes when the scenario distribution is asymmetric (fat downside tails) — the stochastic objective implicitly hedges against tail scenarios in a way the mean-price formulation cannot.
4. **Does full non-anticipativity improve PnL over the h=0-only formulation?** Expected yes — removes the recourse selection problem.
5. **Scenario tree (theoretical):** what branching depth and scenario count would be needed to capture meaningful value-of-information for 38h day-ahead prices?

---

## Key Files

- `src/energy_trading/optimization/battery_optimizer.py`
- `src/energy_trading/optimization/vectorized_battery_optimizer.py`
- `tests/test_optimizer_equivalence.py`

---

## Dependencies

- Needs scenarios from direction 2 to be meaningful.
- The `IConstraint` plug-in pattern should make this a new constraint class, not a rewrite.

---

## Current Approach

### What exists (as of iteration 1)

The `BatteryOptimizer` in `src/energy_trading/optimization/battery_optimizer.py` does NOT
implement a true two-stage stochastic program. Investigation reveals:

1. **Fully independent per-scenario variables**: `_create_variables` creates
   `charge_vars[s][b][h]`, `discharge_vars[s][b][h]`, `soc_vars[s][b][h]`,
   `indicator_vars[s][b][h]` for every `(s, b, h)` combination — each scenario has its
   own independent decision tree.

2. **No linking constraints across scenarios**: `_build_constraints` applies flow-balance
   and mutual-exclusion constraints only within each scenario. There is no constraint
   forcing `charge[s=0, b, h=0] == charge[s=1, b, h=0]` etc.

3. **Averaged objective only**: `_build_objective` averages the profit across scenarios
   using `* (1 / n_scenarios)`. This means the optimizer finds the schedule set that
   *jointly* maximises expected profit, but each scenario can still take a completely
   different action at hour 0 — physically impossible for one battery.

4. **No "VectorizedBatteryOptimizer"**: the direction file references this, but only
   `BatteryOptimizer` exists in the codebase.

### Iteration 1 fix (partial — h=0 only)

Added `two_stage: bool = False` to `BatteryOptimizer.__init__`. When `two_stage=True`,
non-anticipativity linking constraints are added for **hour 0 only**:

```python
charge[s, b, 0] == charge[0, b, 0]     for all s > 0, all b
discharge[s, b, 0] == discharge[0, b, 0]
indicator[s, b, 0] == indicator[0, b, 0]
```

Result: underperforms deterministic MIP by −9.3% (see Experiments). The h=0-only formulation
is internally inconsistent — it creates a "recourse selection" problem for hours 1..H-1
that has no clean solution in backtesting.

### Target for iteration 2: full non-anticipativity (all hours)

Extend the linking constraints to cover **all hours**:

```python
for s in range(1, n_scenarios):
    for b in batteries:
        for h in range(n_hours):
            charge[s,b,h]    == charge[0,b,h]
            discharge[s,b,h] == discharge[0,b,h]
            indicator[s,b,h] == indicator[0,b,h]
```

This eliminates the recourse selection problem — there is one schedule, shared by all scenarios.
The optimizer maximises expected PnL across scenarios, which is equivalent to optimising on
the scenario-mean price trajectory (confirm empirically).

Implementation: extend the `two_stage=True` branch in `_build_constraints` to loop over all h,
not just h=0. No new parameters needed.

---

## Potential Pitfalls

1. **Recourse scenario selection**: After solving, the here-and-now decision (hour 0) is
   shared by construction. But hours 1..H-1 differ per scenario. In a real rolling-horizon
   controller only hour 0 is ever executed — the rest is re-optimized next step. However
   in an offline backtest we must pick ONE recourse path to execute for the whole 38h
   window. Using scenario 0 (q10, conservative) biases the result low; using q90 biases
   high. Using the mean is safe but averages out the value. The "right" approach for
   backtesting is to use the median (q50) recourse schedule.

2. **Two-stage is strictly more constrained than unconstrained multi-scenario**: adding
   non-anticipativity can only reduce (or equal) the objective value. If scenarios are
   very different (q10 vs q90), forcing a common first action may produce a hedge that
   underperforms a deterministic single-scenario MIP on the actual prices.

3. **The scenario set quality matters**: with only 3 scenarios (q10/q50/q90) the two-stage
   MIP may over-hedge. A larger scenario set (e.g. 10–30 scenarios from residual bootstrap)
   would produce a more robust first-stage decision.

4. **Indicator linking is an integer linking constraint**: `indicator[s, b, 0] == indicator[0, b, 0]`
   links binary variables across scenarios. This should be fine for HiGHS but adds
   branching complexity — solve time may increase for large scenario counts.

5. **The "execute scenario 0 schedule" heuristic**: using the scenario 0 (q10) recourse
   path may be suboptimal. The correct production system executes only the hour-0 decision
   and re-optimizes at t=1 with a fresh forecast. In the backtest, this means the
   two-stage PnL advantage is partially obscured by the recourse selection choice.

---

## Experiments

### Iteration 1 (2026-05-09): Two-Stage vs Deterministic MIP

**Setup**: 3 folds (2025-08-21, 2025-09-09, 2025-09-28), n_estimators=100,
horizon=38h, forecast_hour=10.

**Strategies**:
1. `det_mip_q50`: Deterministic single-scenario MIP on MSE XGBoost q50 point forecast.
2. `two_stage_q50_recourse`: Two-stage MIP (`two_stage=True`), 3 scenarios
   (q10/q50/q90), h=0 non-anticipativity constraint, recourse from q50 (scenario 1).
3. `two_stage_q10_recourse`: Same but recourse from q10 (scenario 0, conservative).

**Evaluation**: actual prices used for PnL (not forecast prices).

---

## Results

### Iteration 1 Per-Fold PnL (EUR, actual prices)

| Fold | det_mip_q50 | two_stage_q50_rec | two_stage_q10_rec |
|---|---|---|---|
| 2025-08-21 | 401.79 | 391.28 | 389.15 |
| 2025-09-09 | 848.02 | 657.73 | 572.48 |
| 2025-09-28 | 988.65 | 981.00 | 785.10 |
| **Total (3-fold)** | **2238.47** | **2030.01** | **1746.74** |
| **Mean/fold** | **746.16** | **676.67** | **582.25** |
| **Capture (3-fold)** | **232.4%** | **210.8%** | **181.4%** |

The 3 folds are all from high-volatility Aug–Sep 2025; absolute PnL values
are ~2.7× the locked 10-fold mean per fold (276.46 EUR/fold) and are **not
directly comparable to the locked 85.76% baseline**.

**Key finding**: two_stage_q50_recourse underperforms det_mip_q50 by
**−69.5 EUR/fold (−9.3%)** across all 3 folds (0 wins / 3 folds).
q10 recourse is much worse (−22% vs det).

---

## Analysis

### Why Does Two-Stage Underperform?

The result is expected from theory:

1. **Strictly more constrained**: non-anticipativity forces the h=0 decision
   to hedge across q10/q50/q90. When the deterministic q50 forecast correctly
   predicts the price direction, the hedge weakens the optimal response.

2. **Recourse mismatch**: in a real rolling-horizon setting, only h=0 is ever
   executed. The recourse path (hours 1–37) is re-optimized at t=1 anyway.
   Using q50 recourse here is a reasonable heuristic, but the two-stage PnL
   is intrinsically limited by hour 0 being constrained.

3. **3 scenarios insufficient**: with only q10/q50/q90, the optimizer is
   hedging across a coarse representation of uncertainty. A finer scenario
   set (e.g. 10–30 bootstrap samples) might produce a better hedge.

4. **Solve-time impact**: negligible (<0.03s). Linking constraints at h=0
   (including binary indicator linking) had no measurable impact with 3 scenarios.

### Comparison to Potential Pitfall #2

Pitfall #2 predicted: "two-stage is strictly more constrained — adding
non-anticipativity can only reduce (or equal) the objective value."
This is exactly what was observed. The constraint set is tighter, and
the gain from robust first-stage decisions does not offset the loss.

---

## Next Ideas

1. **More scenarios**: replace q10/q50/q90 with 10–20 residual bootstrap
   scenarios. Better coverage of uncertainty may produce a more valuable
   hedge that overcomes the constraint cost.

2. **Rolling two-stage**: execute only h=0, re-optimize at t=1. The offline
   backtest cannot capture this, but a simulation that re-forecasts every step
   would show whether the two-stage h=0 decision is systematically better.

3. **Scenario weighting**: weight scenarios by forecast reliability (e.g.
   give more weight to q50 when the interquartile range is narrow). This
   could make the hedge adaptive to forecast confidence.

4. **Extend non-anticipativity to h=0..k**: instead of just h=0, freeze
   the first k hours across scenarios. Test k=1,2,4 to find the optimal
   lock-in horizon.
