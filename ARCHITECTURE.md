# Architecture and Refactoring Proposal

This document maps the current package structure, identifies concrete issues in each module, and proposes a refactored design. The primary design constraints are:

1. **Stochastic optimization** — the optimizer must accept multiple price scenarios and solve a single MILP averaging over them.
2. **Covariate support** — all forecasters should optionally accept future covariates, with a disciplined no-time-travel contract.
3. **Clean layering** — the forecasting, optimization, and evaluation layers must have narrow, stable interfaces so each can evolve independently.

---

## Current structure

```
src/energy_trading/
    data/
        battery_model.py              # BatterySpec dataclass
        optimization_input_trajectory.py  # OptimizationInputTrajectory + ForecastOutput alias
        forecast_output.py            # (empty re-export)
        market_type.py
        preprocessing.py
        price.py
        output_storage.py
        load_data.py
        entsoe_api/                   # ENTSO-E data layer
    forecast/
        models/
            base.py                   # ForecastResult, IForecaster, IForecasterWithCovariates
            statistical/
                seasonal_naive.py
                mstl.py
                sarimax.py
            ml/
                mlforecast_xgboost.py
        forecaster.py
    optimization/
        battery_optimizer.py          # BatteryOptimizer (dict-keyed result)
        vectorized_optimizer.py       # VectorizedBatteryOptimizer (numpy result)
    evaluation/
        metrics.py
        simple_battery_simulator.py   # simulated_trading_pnl()
        forecast_validator.py         # ForecastValidator (walk-forward)
    plot/
        ...
```

---

## Issues by module

### `data/optimization_input_trajectory.py`

**Issue 1 — Single trajectory only.**
`OptimizationInputTrajectory` holds one deterministic price series. There is no representation for a set of scenarios, which the stochastic optimizer needs.

**Issue 2 — Dead alias.**
`ForecastOutput = OptimizationInputTrajectory` exists for backwards compatibility but adds noise without providing value. No external callers depend on it.

**Issue 3 — Validation in `__post_init__` is incomplete.**
The check only tests column presence; it does not verify the `ds` column has dtype `Datetime` or that rows are sorted, which causes silent bugs downstream.

---

### `forecast/models/base.py`

**Issue 4 — `IForecasterWithCovariates` is a dead abstraction.**
`MLForecastXGBoost` and `SARIMAXForecaster` both accept covariates but implement `IForecaster`, not `IForecasterWithCovariates`. The separate interface is never actually used by any caller, so it provides no contract enforcement.

**Issue 5 — `ForecastResult.to_optimization_input()` returns a single trajectory.**
This is the only path from a forecast to the optimizer. Once quantile or sample forecasts are supported, there is no way to convert them to multiple scenarios for stochastic dispatch.

**Issue 6 — Verbose module-level docstring with inline examples.**
The module docstring in `base.py` explains design principles at length. That belongs in this document, not in the code.

**Issue 7 — Class-level docstrings repeat parameter descriptions already in `__init__`.**
Both `IForecaster` and `ForecastResult` have docstrings that list parameters and return values that are not actually present in those classes (they describe subclass behaviour). This is misleading.

---

### `forecast/models/statistical/`

**Issue 8 — `_generate_future_dates()` is duplicated across all three statistical forecasters.**
`SeasonalNaive`, `MSTLForecaster`, and `SARIMAXForecaster` all contain essentially the same inline date generation logic. In `SeasonalNaive` it is inlined in `predict()`; in the others it is a private method. The implementation differs slightly in each.

**Issue 9 — `from typing import Optional, List` in `mstl.py` and `sarimax.py`.**
Python 3.11 supports `X | None` and `list[X]` natively. The old `typing` imports are unnecessary and inconsistent with `seasonal_naive.py` which already uses the modern syntax.

**Issue 10 — Excessively long module docstrings.**
Each statistical forecaster has a 30-40 line module docstring containing references, usage examples, and design notes. Most of this is redundant with the class docstring. Single-purpose modules don't need both.

**Issue 11 — `__repr__` methods.**
`SeasonalNaive.__repr__` spans 10 lines for a trivial formatting job. Python's `dataclass` `__repr__` or a one-line `f-string` suffices.

---

### `optimization/battery_optimizer.py`

**Issue 12 — `ModelBuilder.build()` calls `df.iterrows()` on a Polars DataFrame.**
`OptimizationInputTrajectory.forecast_df` is a Polars DataFrame. `df.copy()` returns a Polars DataFrame, and Polars does not have `iterrows()`. This is a latent bug: `BatteryOptimizer` will raise `AttributeError` if called, because the backtest uses `VectorizedBatteryOptimizer` exclusively.

**Issue 13 — Objective normalization is wrong.**
```python
expr = expr * 1 / (len(self.forecasts) * len(df) * len(self.batteries))
```
Normalizing by the number of hours (`len(df)`) changes the scale of the objective but does not affect the optimal solution. It is non-standard, undocumented, and inconsistent with `VectorizedBatteryOptimizer` which normalizes only by `n_scenarios`. Remove the `len(df)` factor.

**Issue 14 — Two optimizer implementations with incompatible result schemas.**
`BatteryOptimizer` returns `OptimizationResult(soc: dict, charge: dict, discharge: dict)`.
`VectorizedBatteryOptimizer` returns `OptimizationResult(soc: np.ndarray, charge: np.ndarray, discharge: np.ndarray, objective_value: float, solve_time: float)`.
Both classes are named `OptimizationResult` but live in different modules and are structurally incompatible. Any code that calls one optimizer cannot be swapped to the other without changes.

**Issue 15 — `BatteryOptimizer` has no tests and is not used in the backtest.**
The backtest uses `VectorizedBatteryOptimizer`. `BatteryOptimizer` has known bugs (issue 12) and is not covered by `test_optimizer_equivalence.py` (which only compares the vectorized implementation against itself).

**Issue 16 — `IConstraint` uses `@abstractmethod` from `abc` but does not inherit `ABC`.**
```python
class IConstraint:
    @abstractmethod
    def apply(...): ...
```
Without `ABC` as a base class, `@abstractmethod` is ignored at runtime: concrete subclasses without `apply()` will not raise `TypeError` on instantiation.

---

### `evaluation/forecast_validator.py`

**Issue 17 — Emoji output.**
```python
print(f"⚠️  Warning: Only {len(valid_candidates)} valid test periods found")
print("✅ Validation Complete")
print("  ✓ Low bias (well-calibrated)")
print("  ❌ Poor forecast quality (<20% of perfect PnL)")
```
Emojis in stdout output are unprofessional in a library and break non-UTF-8 terminals.

**Issue 18 — `import matplotlib.pyplot as plt` at module level.**
Matplotlib is an optional heavy dependency. Importing it unconditionally means any code that imports `ForecastValidator` pays the import cost even if no plots are ever generated. Move the import inside `plot_diagnostics()`.

**Issue 19 — `ForecastValidator` is tightly coupled to `SimpleBatterySimulator`.**
The validator imports and calls `simulated_trading_pnl()` directly. A forecaster validator should not know how to simulate a battery. Pass a scoring function as a parameter, or compute PnL in the backtest script and keep the validator focused on forecast metrics.

**Issue 20 — `validate()` calls `forecaster.predict()` with `**predict_kwargs`.**
This forwards arbitrary keyword arguments to `predict()`, but different forecaster types have different signatures (`IForecaster` vs `IForecasterWithCovariates`). The contract is invisible to static analysis.

**Issue 21 — `_find_test_timestamps()` calls `all_timestamps.index(ts)` in a loop.**
This is O(N) per candidate, O(N²) total. For large datasets this is slow.

---

### `evaluation/simple_battery_simulator.py`

**Issue 22 — `SimpleBatterySimulator` class is a thin wrapper with no state.**
The class constructor stores two floats and `calculate_pnl()` calls the free function. There is no benefit to the class; callers can use `simulated_trading_pnl()` directly. Either remove the class or give it meaningful state (e.g., a `BatterySpec`).

**Issue 23 — `simulated_trading_pnl` parameter `percentiles` is mislabelled.**
The docstring says "Renaming to be clearer about the fraction" in the signature comment `percentiles: float = 0.33  # Renaming to be clearer about the fraction`. This is a code comment that leaked into production — rename the parameter to `trading_fraction`.

**Issue 24 — The greedy simulator does not use `BatterySpec`.**
It accepts raw floats `battery_capacity_mwh` and `battery_power_mw`. The `BatterySpec` dataclass already models exactly these parameters plus efficiency. Consistency with the optimizer requires accepting `BatterySpec`.

---

## Proposed design

### Interface changes

#### `OptimizationInputTrajectory` → support multiple scenarios

```python
@dataclass(frozen=True)
class PriceTrajectory:
    """A single deterministic price series."""
    ds: pl.Series       # Datetime, sorted, no gaps
    prices: pl.Series   # EUR/MWh, same length as ds
    freq: str


@dataclass(frozen=True)
class OptimizationInput:
    """
    One or more price trajectories for battery dispatch.
    Single trajectory = deterministic; multiple = stochastic.
    """
    trajectories: list[PriceTrajectory]
    quantity_name: str = "price"

    @property
    def n_scenarios(self) -> int:
        return len(self.trajectories)

    @property
    def n_hours(self) -> int:
        return len(self.trajectories[0].ds)
```

This replaces both `OptimizationInputTrajectory` and the unused `ForecastOutput` alias. The optimizer accepts `OptimizationInput` always; single-scenario callers pass `trajectories=[single_trajectory]`.

#### `ForecastResult` → scenario conversion

```python
@dataclass(frozen=True)
class ForecastResult:
    forecast_df: pl.DataFrame  # columns: ds, {quantity_name}[, quantile cols, sample cols]
    quantity_name: str
    freq: str
    model_name: str
    training_time_seconds: float | None = None

    def to_deterministic(self) -> OptimizationInput:
        """Point forecast → single scenario."""

    def to_quantile_scenarios(self, quantiles: list[float]) -> OptimizationInput:
        """Each quantile column → one scenario."""

    def to_sample_scenarios(self, n: int | None = None) -> OptimizationInput:
        """Each sample column → one scenario, optionally subsample to n."""
```

#### `IForecaster` — single interface with optional covariates

Drop `IForecasterWithCovariates`. The `predict()` signature accepts an optional `covariates` argument on the base class:

```python
class IForecaster(ABC):
    @abstractmethod
    def fit(self, train_df: pl.DataFrame) -> None: ...

    @abstractmethod
    def predict(
        self,
        horizon: int,
        covariates: pl.DataFrame | None = None,
    ) -> ForecastResult: ...

    @property
    @abstractmethod
    def model_name(self) -> str: ...
```

Models that do not use covariates ignore the argument. Models that require them raise `ValueError` if `covariates is None`. This is simpler than a separate interface and works with static analysis.

The `covariates` DataFrame contract:
- Columns: `ds` (Datetime) + one column per covariate, named consistently with training data.
- Must cover exactly `horizon` future timestamps.
- Must not contain the target variable (enforced in `fit()`).

#### Optimizer — unified result schema

Delete `BatteryOptimizer`. Keep `VectorizedBatteryOptimizer` as the single implementation, renamed to `BatteryOptimizer`. Change its input from `list[OptimizationInputTrajectory]` to `OptimizationInput`:

```python
class BatteryOptimizer:
    def __init__(
        self,
        batteries: list[BatterySpec],
        optimization_input: OptimizationInput,
    ): ...

    def solve(self) -> OptimizationResult: ...
```

`OptimizationResult` keeps the numpy array schema (it is efficient and already tested). Add `solve_time` consistently.

#### Greedy simulator — accept `BatterySpec`

```python
def greedy_pnl(
    actual_prices: np.ndarray,
    forecast_prices: np.ndarray,
    battery: BatterySpec,
    trading_fraction: float = 0.33,
) -> float: ...
```

Remove `SimpleBatterySimulator` class. The free function is the public API.

---

### Code duplication to eliminate

**Future date generation.** Extract to a shared utility:

```python
# src/energy_trading/utils/time.py
def future_timestamps(last_known: datetime, horizon: int, freq: str) -> list[datetime]:
    """Return `horizon` timestamps starting one `freq` step after `last_known`."""
```

All three statistical forecasters and `MLForecastXGBoost.predict()` use this pattern; replace all four with a call to this function.

---

### Files to delete or consolidate

| File | Action |
|---|---|
| `data/forecast_output.py` | Delete (empty re-export) |
| `data/optimization_input_trajectory.py` | Replace with `OptimizationInput` + `PriceTrajectory` |
| `optimization/battery_optimizer.py` | Delete (broken, unused) |
| `forecast/models/base.py` module docstring | Trim to 3 lines |
| `evaluation/simple_battery_simulator.py` `SimpleBatterySimulator` class | Delete wrapper; keep free function renamed to `greedy_pnl` |

---

### Checklist of fixes ordered by priority

1. **Fix `IConstraint`** — add `ABC` as base class (one-line fix, prevents silent interface violations).
2. **Delete `BatteryOptimizer`** — remove the broken dict-keyed implementation entirely rather than fixing the Polars bug, since `VectorizedBatteryOptimizer` already covers all real use cases.
3. **Remove emojis from `ForecastValidator`** — mechanical find/replace.
4. **Move `matplotlib` import inside `plot_diagnostics()`** — one-line change, eliminates mandatory heavy import.
5. **Replace `Optional[X]` / `List[X]` with `X | None` / `list[X]`** — `mstl.py`, `sarimax.py`.
6. **Extract `future_timestamps()` utility** — eliminate duplicated date logic in four places.
7. **Rename `percentiles` → `trading_fraction` in `simulated_trading_pnl`** — rename parameter and update all callers.
8. **Delete `ForecastOutput` alias and `forecast_output.py`** — backwards-compat shim with no external users.
9. **Introduce `PriceTrajectory` + `OptimizationInput`** — enables stochastic optimizer without breaking existing single-scenario callers.
10. **Add `to_quantile_scenarios()` / `to_sample_scenarios()` to `ForecastResult`** — wires probabilistic forecasts to the stochastic optimizer.
11. **Merge `IForecasterWithCovariates` into `IForecaster`** — simpler contract, same expressiveness.
12. **Rename `VectorizedBatteryOptimizer` to `BatteryOptimizer`** and accept `OptimizationInput`.
13. **Delete `SimpleBatterySimulator` class** — callers use `greedy_pnl()` directly.
14. **Fix `_find_test_timestamps()` O(N²) scan** — build a `{ts: idx}` dict once, then look up in O(1).
15. **Decouple `ForecastValidator` from `simulated_trading_pnl`** — accept a `scorer: Callable[[np.ndarray, np.ndarray], float] | None` parameter; default `None` skips PnL computation.
