# Directions Index

Priority-ordered backlog. Re-rank after every evaluate phase.
Status: `[todo]` | `[ongoing]` | `[blocked]` | `[done]`

PnL targets and results below (85.76%, 90.76%, 21.39% and so on) predate the 2026-12-05
evaluation fix and are not comparable with current numbers. Measure new work against the
"Evaluation baseline v2" table in `autoresearch.md`.

---

## Priority Ranking

| # | Direction | Status | Last updated |
|---|---|---|---|
| 1 | [spike_prediction_cvar.md](directions/spike_prediction_cvar.md) | [done] iter 3/3 | 2026-05-10 |
| 2 | [nwp_causal_pipeline.md](directions/nwp_causal_pipeline.md) | [ongoing] iter 3/6 | 2026-05-10 |
| — | [merit_order_modeling.md](directions/merit_order_modeling.md) | [done] iter 12/12 | 2026-05-09 |
| — | [forecast_feature_engineering_v2.md](directions/forecast_feature_engineering_v2.md) | [paused] | 2026-05-09 |
| — | [stochastic_program.md](directions/stochastic_program.md) | [paused] | 2026-05-09 |
| — | [cvar_optimization.md](directions/cvar_optimization.md) | [paused] | 2026-05-09 |
| — | [forecast_error_analysis.md](directions/forecast_error_analysis.md) | [done] | 2026-05-09 |
| — | [uncertainty_modelling.md](directions/uncertainty_modelling.md) | [done] | 2026-05-09 |

---

## Rationale for current ordering

**spike_prediction_cvar is the new active direction.** nwp_causal_pipeline is paused at iter 3/6 pending this direction's results — iter 4 of nwp_causal_pipeline (import conditioning) can reuse the spike scenario infrastructure once it exists.

**spike_prediction_cvar (3 iters):** Build a probabilistic spike classifier (LR vs XGBoost) from NWP + residual demand features, construct spike-augmented price scenarios with calibrated fat tails, integrate into CVaR dispatch. Target: break the mean-price equivalence theorem and exceed 90.76% PnL capture.

**nwp_causal_pipeline (3 iters remaining):** Iters 1-3 complete. Iter 4 (import conditioning), iter 5 (CVaR dispatch — now superseded by spike_prediction_cvar), iter 6 (XGBoost+NWP final eval) remain. Resume after spike_prediction_cvar completes.

---

**Prior rationale (preserved):**

**Merit-order modeling was the singular active direction.** The previous angles (additional feature engineering on top of XGBoost-on-price, stochastic MIP refinements) are paused. The hypothesis is that we can get more from rebuilding the forecasting problem causally — forecast renewable generation and demand, synthesise price via the empirical merit-order curve — than from squeezing more out of direct price models that already reached 90.76%.

This direction has 12 iterations sized for one Sonnet subagent each, organised in 4 phases:
- Phase A (1–3): historical analysis, censoring diagnostic, generation profiles
- Phase B (4–7): generation forecasts (linear, then RF where needed), demand forecast
- Phase C (8–9): empirical merit-order curve, deterministic causal pipeline end-to-end
- Phase D (10–12): quantile forecasts, stochastic scenarios, full causal stochastic pipeline

All 12 iterations will run regardless of intermediate PnL results — the value of the causal direction is explainability and extensibility, not just raw performance. Paused directions may resume after merit_order_modeling completes.

Current reconciled state: merit_order_modeling completed all 12 iterations. Final result:
deterministic causal point dispatch remains best within the causal pipeline at 21.39% PnL capture,
far below the locked baseline 85.76%. Stochastic greedy variants underperformed. Treat this
direction as complete unless a new direction explicitly targets import/export residual supply,
weather/NWP, probabilistic residual-demand pricing, spike-event modeling, or full-horizon
non-anticipative stochastic MIP.

**Done (preserved for reference):**
- forecast_error_analysis (v1): best 90.76% with residual_load lag-168.
- uncertainty_modelling: full quantile stack exists; MIP doubles greedy PnL; naive quantile-greedy heuristic underperforms; stochastic MIP is the right vehicle.
