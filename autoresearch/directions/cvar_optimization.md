# Direction: CVaR (Conditional Value at Risk) Objective

**Status:** [todo]  
**Priority:** 4  
**iteration_count:** 0  
**max_iterations:** 3  
**Goal:** Add a CVaR term to the stochastic optimizer to make the battery strategy risk-aware.

---

## Motivation

Expected PnL maximization treats all scenarios equally. In practice, a battery operator may
prefer a strategy that avoids catastrophic outcomes (e.g. being forced to discharge at very low
prices) even at the cost of some expected PnL.

CVaR at level α is the expected loss in the worst (1-α)% of scenarios. Adding a CVaR penalty
to the objective creates a risk-return tradeoff controlled by a single parameter λ:

    max  E[PnL] - λ · CVaR_α[PnL]

This is a standard linear reformulation (Rockafellar & Uryasev 2000) — no new integer variables,
just a few auxiliary continuous variables and one auxiliary parameter ζ per scenario.

---

## Research Questions

1. What values of α and λ are sensible for day-ahead battery arbitrage?
2. Does CVaR penalization meaningfully change the dispatch strategy, or is the effect small
   given the short (24–48h) horizon?
3. How does the CVaR term interact with the scenario count — does it require more scenarios
   for stable gradient estimates?

---

## Key Reference

Rockafellar & Uryasev (2000): "Optimization of Conditional Value-at-Risk."
Linear MIP reformulation: introduce auxiliary variable ζ (VaR estimate) and slack variables
η_s ≥ 0 per scenario. CVaR_α = ζ + (1/(1-α)) · E[η_s], where η_s = max(0, -PnL_s - ζ).

---

## Dependencies

- Requires a working stochastic program with first-stage sharing (direction 3).
- Needs multiple scenarios (direction 2).

---

## Current Approach

_To be filled in during Research phase._

---

## Potential Pitfalls

- If λ is too large, the optimizer will be overly conservative and PnL will collapse.
- CVaR with too few scenarios is numerically unstable — need at least 1/(1-α) scenarios to have
  meaningful tail estimates (e.g. α=0.95 → need ≥20 scenarios).

---

## Experiments

_To be filled in during Experiment phase._

---

## Results

_To be filled in during Evaluate phase._

---

## Analysis

_To be filled in during Evaluate phase._

---

## Next Ideas

_To be filled in during Reprioritize phase._
