# Stochastic MIP Feasibility: Full-Horizon Non-Anticipative Dispatch

**Date:** 2026-05-10  
**Task:** 003 — Full-Horizon Stochastic Dispatch Feasibility

---

## 1. Complexity Estimate

For full non-anticipativity (charge[h] identical across ALL scenarios for ALL hours):

| Parameter | Count |
|---|---|
| Decision variables | 4 * B * H (charge, discharge, indicator, soc — all shared) |
| S=5, H=38, B=1 | 152 variables |
| S=20, H=38, B=1 | 152 variables (same — S doesn't add variables) |
| Constraints | ~114 (SOC, mutual exclusion, flow balance — not multiplied by S) |

**Key insight:** Full non-anticipativity collapses S*B*H variables down to just B*H.
The scenario structure does not increase the problem size at all. This is trivially
small for HiGHS — solve times were 12–21 ms in experiments.

Compare to `two_stage=True` (h=0-only) in BatteryOptimizer which keeps S full sets of
variables (S*4*B*H) plus 3*(S-1)*B linking constraints. Full non-anticipativity is
**simpler and smaller** than the partial two-stage formulation.

---

## 2. Mathematical Analysis: Mean-Price Equivalence

The full non-anticipative objective is:

```
max (1/S) * sum_s sum_h p[s,h] * (d[h] - c[h])
```

Since d[h] and c[h] are **scenario-independent** (the core constraint of full
non-anticipativity), they factor out of the scenario sum:

```
= sum_h (1/S * sum_s p[s,h]) * (d[h] - c[h])
= sum_h mean_p[h] * (d[h] - c[h])
```

**This is exactly mean-price deterministic optimisation.** There is no difference.

### When non-equivalence arises (conditions NOT met here)

Non-equivalence between stochastic and mean-price optimisation requires at least one of:

1. **Non-linear objective**: e.g. a risk measure like CVaR or variance penalty.
   Example: `max E[PnL] - lambda * CVaR(PnL)` cannot be factored into mean-price.

2. **Price-impact (non-linear constraints)**: if large batteries move the market price,
   the price term depends on the decision — quadratic or bilinear terms break linearity.

3. **Scenario-dependent decisions (scenario tree)**: if decisions ARE allowed to differ
   per scenario after some branching hour k, then each branch uses its own subset of
   scenario prices — not the mean. This is the proper stochastic-programming formulation
   but is much more complex to implement.

4. **Partially-shared decisions (two-stage)**: in a two-stage program where h=0 decisions
   are shared but h=1..H-1 are free, the objective is a mix of shared and scenario-specific
   terms. The shared-hour terms reduce to mean price; the recourse terms don't. But with
   full non-anticipativity (all hours shared), there are no recourse terms.

### Empirical confirmation

The experiment ran both formulations on identical inputs:
- Objective value difference: **0.000000 EUR** (machine epsilon)
- Max charge schedule difference: **0.000000 MW**
- Max discharge schedule difference: **0.000000 MW**

The stochastic formulation with S=5 asymmetric fat-tailed scenarios produced **identically
the same schedule** as deterministic mean-price optimisation. This confirms the theory.

---

## 3. Why the direction file claim is technically wrong

The `stochastic_program.md` direction states:

> "This is NOT equivalent to optimising on the scenario-mean price trajectory when scenarios
> are asymmetric. With a fat-tailed downside...the scenario-weighted objective implicitly
> penalises charging in hours with high downside risk more than the mean price would suggest."

This claim is **incorrect for a linear objective**. For battery dispatch with linear PnL,
the scenario-weighted objective IS equivalent to mean-price regardless of scenario asymmetry.
The claim applies only when a non-linear risk measure (CVaR, variance) is added to the objective.

The direction file's motivation for the stochastic program — that it hedges against downside
tails — only holds if CVaR or a similar risk term is in the objective.

---

## 4. When Full Non-Anticipativity Actually Matters

### It doesn't matter for linear dispatch PnL

For a linear battery dispatch model maximising expected PnL, full non-anticipativity with
S scenarios is identical to a single deterministic solve on mean prices. No computational
complexity is added, no new information is captured.

### It does matter in these contexts

| Context | Why it matters |
|---|---|
| **CVaR penalty** | `max E[PnL] - λ*CVaR_α(PnL)`: CVaR is non-linear in scenarios, cannot reduce to mean-price |
| **Variance penalty** | `max E[PnL] - λ*Var(PnL)`: same reason — quadratic in scenario outcomes |
| **Scenario tree (partial look-ahead)** | h=0..k shared, h=k+1..H branch-specific: recourse uses non-mean scenario subsets |
| **Rolling horizon** | Each step re-optimises with fresh scenarios; h=0 decision from stochastic solve may differ from mean-price solve in a sequence |
| **Price-impact modelling** | Battery large enough to affect market price: non-linear constraints break linearity |

### Practical recommendation

For a portfolio system optimising expected PnL:
- **Use deterministic mean-price solve** — identical result to full non-anticipativity, simpler, faster.
- **Add CVaR term** if downside risk matters: `max E[PnL] - λ*CVaR_0.1(PnL)`. This IS scenario-dependent and cannot reduce to mean-price.
- **Scenario tree** if value-of-information from intra-day price revelation is important. Complex to implement; defer until rolling-horizon framework is built.

---

## 5. Recommendation: Is Full Non-Anticipativity Worth Pursuing?

**As currently formulated (linear PnL): No.** It is computationally equivalent to mean-price
and adds no value. The implementation in `NonAnticipatativeStochasticOptimizer` is correct
and correct to use, but it is just a mean-price solver with extra steps.

**Future extension with CVaR: Yes.** Adding a CVaR term to the objective would:
1. Make the stochastic formulation non-equivalent to mean-price
2. Provide downside protection that has real economic value in volatile markets
3. Require per-scenario PnL variables — modest increase in problem size (O(S) additional vars)

**Scenario tree: Deferred.** Requires scenario clustering, branching logic, and branch-specific
variables. Only relevant for intra-day rolling horizon with fast re-forecasting. Not needed
for day-ahead dispatch.

---

## 6. Experiment Results

- Solve time (S=5, H=38, B=1): 12–22 ms (HiGHS, macOS)
- Objective value stochastic vs deterministic: **identical (0.000 EUR difference)**
- Schedule stochastic vs deterministic: **identical (0.000 MW difference)**
- 4 plots saved to: `experiments/results/stochastic_mip_feasibility/`

---

## 7. Files

- `src/energy_trading/optimization/nonanticipative_stochastic_optimizer.py`
- `tests/test_nonanticipative_stochastic_optimizer.py` (19 tests, all passing)
- `experiments/merit_order_stochastic_mip_feasibility.py`
- `experiments/results/stochastic_mip_feasibility/{01..04}_*.png`
