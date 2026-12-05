# Architecture

This started as a refactoring plan and most of it is now in the code: `types.py` with `BatterySpec`,
`PriceTrajectory` and `OptimizationInput`, the four-layer split, a single `BatteryOptimizer` that takes N
scenarios, and `greedy_pnl` / `mip_pnl` / `ForecastValidator` in the evaluation layer.
`ForecastResult.to_scenarios()` was never added; scenario generation lives in `forecast/scenarios.py`.
The "Current state" and "Current issues" subsections describe the code before the refactor.

Added after this plan was written:

- `merit_order/`: supply stack, residual price curve, import/export layer, spike classifier and spike scenarios
- `analysis/`: generation profiles and capacity censoring diagnostics
- `forecast/models/linear/`: Ridge and RandomForest direct multi-step forecasters
- `optimization/nonanticipative_stochastic_optimizer.py` and `cvar_battery_optimizer.py`

## Goals

1. Four clean layers with narrow interfaces between them — no layer imports from a layer above it.
2. Every layer is independently testable.
3. The optimizer accepts multiple price scenarios (stochastic dispatch) without changing the forecasting layer.
4. All forecasters accept optional covariates through a single unified interface.
5. Remove dead code, emojis, duplicate logic, and inconsistent type usage.

---

## Proposed layer map

```
types.py  (package root — no internal imports)
    BatterySpec                   — physical battery parameters (frozen dataclass)
    PriceTrajectory               — single price series: (ds: ndarray, prices: ndarray)
    OptimizationInput             — one or more trajectories (1 = deterministic, N = stochastic)

Layer 1: data
    ENTSOERawDataManager          — fetch / cache raw ENTSO-E market data
    RawDataCache                  — parquet-based incremental cache
    load_market_data()            — load + normalize a parquet/csv snapshot
    (Polars DataFrames with columns: ds, price, demand, gen_solar, ...)

Layer 2: forecast
    future_timestamps()           — shared date-generation utility
    IForecaster                   — abstract fit / predict
    ForecastResult                — point + optional quantile columns
    ForecastResult.to_single()    — → OptimizationInput (1 scenario)
    ForecastResult.to_scenarios() — → OptimizationInput (N scenarios from quantile cols)
    SeasonalNaive / MSTL / SARIMAX / MLForecastXGBoost

Layer 3: optimization
    BatteryOptimizer              — accepts OptimizationInput + list[BatterySpec]
    OptimizationResult            — numpy arrays (n_scenarios, n_batteries, n_hours)

Layer 4: evaluation
    compute_all_metrics()         — pointwise accuracy (WAPE, MAE, RMSE, bias, ...)
    greedy_pnl()                  — threshold-based simulation; returns EUR float
    mip_pnl()                     — reprice an optimizer schedule at actual prices
    ForecastValidator             — walk-forward validation (forecast metrics only)
```

Dependency arrows:

```
types.py  ←  data  ←  forecast  ←  optimization  ←  evaluation  ←  examples/scripts
```

`types.py` sits at the package root (`src/energy_trading/types.py`) and has **no imports from anywhere inside the package**. It only uses stdlib and numpy. Every other layer imports from it freely without creating circular dependencies.

This is where `BatterySpec`, `PriceTrajectory`, and `OptimizationInput` live — they are shared domain types that the forecast layer produces and the optimization layer consumes. Putting them in either layer would force the other to import upward.

The data layer produces plain Polars DataFrames and knows nothing about batteries or trajectories. Scripts sit outside all layers and may import from any of them.

---

## Layer 1 — data

Scope: raw market data only. No battery, no trajectory, no optimizer concept.

### Current state

`src/energy_trading/data/` currently mixes raw-data concerns with types that belong in higher layers:

| File | What it contains | Action |
|---|---|---|
| `entsoe_api/` | ENTSO-E fetch + cache | Keep, no changes |
| `load_data.py` | `load_market_data()` helper | Keep, no changes |
| `battery_model.py` | `BatterySpec` frozen dataclass | Move to `types.py` |
| `optimization_input_trajectory.py` | `OptimizationInputTrajectory` + `ForecastOutput` alias | Replace — move to `types.py` as `PriceTrajectory` + `OptimizationInput` |
| `forecast_output.py` | Empty re-export | Delete |
| `market_type.py`, `preprocessing.py`, `price.py`, `output_storage.py` | Mixed utilities | Keep where they are |

### Public API after refactor

```python
# data layer exports only:
load_market_data(path: Path) -> pl.DataFrame   # ds, price, demand, gen_solar, ...
ENTSOERawDataManager(...)
RawDataCache(...)
```

The data layer produces `pl.DataFrame` with a `ds` datetime column and numeric quantity columns. Everything else is the forecast layer's responsibility.

---

## `types.py` — shared domain types

`src/energy_trading/types.py` — no imports from within the package; only stdlib and numpy.

```python
# types.py
@dataclass(frozen=True)
class BatterySpec:
    name: str
    capacity_mwh: float
    initial_soc_mwh: float
    max_charge_power_mw: float
    max_discharge_power_mw: float
    eff_charge: float
    eff_discharge: float
    min_soc_mwh: float
    max_soc_mwh: float
    degradation_cost_per_mwh: float | None = None
    max_cycles_per_day: int | None = None
    # __post_init__ validates ranges — logic unchanged from current battery_model.py

@dataclass(frozen=True)
class PriceTrajectory:
    """Single deterministic price series."""
    ds: np.ndarray      # datetime64[ns], sorted, shape (H,)
    prices: np.ndarray  # float64, EUR/MWh, shape (H,)
    freq: str

@dataclass(frozen=True)
class OptimizationInput:
    """One or more price trajectories — the handoff from forecast to optimizer."""
    trajectories: list[PriceTrajectory]
    quantity_name: str = "price"

    @property
    def n_scenarios(self) -> int: return len(self.trajectories)
    @property
    def n_hours(self) -> int: return len(self.trajectories[0].ds)
```

`OptimizationInput` is always the type flowing into the optimizer. Single-scenario callers pass `trajectories=[one]`. No conditional branching needed anywhere.

---

## Layer 2 — forecast

Scope: date utilities, forecaster interface, model implementations. Imports from `types.py` only (not from `data/` — forecasters receive a pre-loaded `pl.DataFrame`, they do not load data themselves).

```python
# forecast/utils.py
def future_timestamps(last_known: datetime, horizon: int, freq: str) -> list[datetime]:
    """Return `horizon` timestamps spaced by `freq` after `last_known`."""
```

Used by every forecaster's `predict()` — eliminates four separate inline date-generation implementations.

### Interface changes

**Unified `IForecaster` — drop `IForecasterWithCovariates`:**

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

Models that need covariates raise `ValueError("covariates required")` when `covariates is None`. Models that don't need them ignore the argument. One interface, no subtype confusion, works with static analysis.

**`ForecastResult` — scenario conversion:**

```python
@dataclass(frozen=True)
class ForecastResult:
    forecast_df: pl.DataFrame   # columns: ds, {quantity_name}[, {quantity_name}_qNN, ...]
    quantity_name: str
    freq: str
    model_name: str
    training_time_seconds: float | None = None

    def get_point_forecast(self) -> pl.Series: ...       # unchanged
    def to_single(self) -> OptimizationInput: ...        # replaces to_optimization_input()
    def to_quantile_scenarios(self, quantiles: list[float]) -> OptimizationInput: ...
```

`to_single()` converts the point forecast column to one `PriceTrajectory`. `to_quantile_scenarios()` converts each `{quantity_name}_qNN` column to a separate trajectory — the stochastic dispatch path.

### Current issues in this layer

- `IForecasterWithCovariates` is never enforced by callers — dead abstraction. Delete it.
- `_generate_future_dates` / inline date arithmetic duplicated across all four forecasters. Replace with `future_timestamps()`.
- `ForecastResult.to_optimization_input()` returns `OptimizationInputTrajectory` — rename to `to_single()`, return `OptimizationInput`.
- `Optional[X]` / `List[X]` from `typing` in `mstl.py` and `sarimax.py`. Use `X | None` / `list[X]`.
- Module-level docstrings in statistical forecasters are 30–40 lines. Trim to ≤3 lines.
- `MLForecastXGBoost.fit()` accepts `pd.DataFrame | pl.DataFrame`; interface specifies `pl.DataFrame`. Normalize: accept only `pl.DataFrame` in the signature (internal conversion to pandas is an implementation detail).
- `MLForecastXGBoost` extends `IForecasterWithCovariates` → change to `IForecaster`.
- `SARIMAXForecaster` extends `IForecasterWithCovariates` → change to `IForecaster`.

---

## Layer 3 — optimization

Scope: MILP formulation, HiGHS solve, result extraction. Imports from the forecast layer only.

### Current issues

- Two incompatible implementations: `BatteryOptimizer` (dict-keyed result, broken `iterrows()` on Polars) and `VectorizedBatteryOptimizer` (numpy result, correct). Only the vectorized one is used in practice.
- `BatteryOptimizer.ModelBuilder.build()` calls `df.iterrows()` on a Polars DataFrame → `AttributeError` at runtime.
- `IConstraint` uses `@abstractmethod` without inheriting `ABC` → decorator silently ignored.
- Two classes named `OptimizationResult` in different modules with incompatible schemas.
- `VectorizedBatteryOptimizer` takes `list[OptimizationInputTrajectory]`, not `OptimizationInput`.

### Proposed public API

```python
# optimization/battery_optimizer.py  (replaces vectorized_optimizer.py; old battery_optimizer.py deleted)
class BatteryOptimizer:
    def __init__(
        self,
        batteries: list[BatterySpec],
        optimization_input: OptimizationInput,
    ): ...

    def solve(self) -> OptimizationResult: ...

@dataclass
class OptimizationResult:
    soc: np.ndarray        # (n_scenarios, n_batteries, n_hours)
    charge: np.ndarray     # (n_scenarios, n_batteries, n_hours)
    discharge: np.ndarray  # (n_scenarios, n_batteries, n_hours)
    objective_value: float
    solve_time: float
```

The internal MILP formulation is unchanged — this is a rename and constructor signature change only. The price arrays are read from `optimization_input.trajectories[s].prices` instead of `forecast.forecast_df[quantity_name].values`.

Delete `optimization/battery_optimizer.py` (the broken dict-keyed version). Rename `vectorized_optimizer.py` → `battery_optimizer.py` and rename the class.

---

## Layer 4 — evaluation

Scope: forecast accuracy metrics, PnL computations, walk-forward validation. Imports from forecast layer (for `IForecaster`, `ForecastResult`) only — does not import from optimization.

### Current issues

- `ForecastValidator` imports and calls `simulated_trading_pnl()` directly — evaluation imports from optimization, coupling the two layers.
- `ForecastValidator` has emoji output (`⚠️`, `✅`, `❌`, `✓`).
- `matplotlib.pyplot` imported at module level — mandatory heavy import for all callers.
- `_find_test_timestamps()` calls `list.index(ts)` inside a loop — O(N²).
- `SimpleBatterySimulator` class is a stateless wrapper over `simulated_trading_pnl()` — no reason to exist.
- `simulated_trading_pnl` parameter named `percentiles` — misleading (it is a fraction).
- `simulated_trading_pnl` accepts raw floats; `BatterySpec` already models those parameters.

### Proposed public API

```python
# evaluation/metrics.py — unchanged (already clean)
def compute_all_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]: ...

# evaluation/pnl.py — new file, replaces simple_battery_simulator.py
def greedy_pnl(
    actual_prices: np.ndarray,
    forecast_prices: np.ndarray,
    battery: BatterySpec,
    trading_fraction: float = 0.33,
) -> float: ...

def mip_pnl(
    actual_prices: np.ndarray,
    charge: np.ndarray,
    discharge: np.ndarray,
    degradation_cost_per_mwh: float = 0.0,
) -> float: ...

# evaluation/forecast_validator.py — keep class; remove battery coupling
class ForecastValidator:
    def validate(
        self,
        forecaster: IForecaster,
        data_df: pl.DataFrame,
        quantity_name: str = "price",
    ) -> ValidationResults: ...

    def plot_diagnostics(self, results: ValidationResults) -> plt.Figure: ...
    def print_summary(self, results: ValidationResults) -> None: ...
```

`ForecastValidator.validate()` computes only forecast accuracy metrics (WAPE, MAE, RMSE, bias). PnL computation is the backtest script's job — it already has the optimizer result. `mip_pnl()` is a pure repricing function; it does not run the optimizer.

Delete `evaluation/simple_battery_simulator.py`. Move the greedy logic to `evaluation/pnl.py` under the renamed `greedy_pnl()`.

---

## Script — `examples/run_walk_forward_backtest.py`

### Current issues

- `calculate_mip_pnl()` constructs `OptimizationInputTrajectory` passing a pandas DataFrame (`.to_pandas()`) even though the type hint says Polars.
- `predict_model()` is a dead function — both branches do the same thing.
- `PerfectForecast.predict_from_actuals()` is a non-standard method requiring a special branch in the fold loop.
- Model factories are split between `make_model()`, `make_mstl()`, and `make_sarimax()` — inconsistent.

### Proposed fold loop

```python
for model_key in config.models:
    model = make_model(model_key, config)
    model.fit(train_df)
    result = model.predict(horizon=config.horizon_hours)

    opt_input = result.to_single()
    opt_result = BatteryOptimizer(batteries=[battery], optimization_input=opt_input).solve()

    realized_pnl = mip_pnl(
        actual_prices=actual_prices,
        charge=opt_result.charge[0, 0, :],
        discharge=opt_result.discharge[0, 0, :],
        degradation_cost_per_mwh=config.degradation_cost_per_mwh,
    )
    greedy = greedy_pnl(actual_prices, result.get_point_forecast().to_numpy(), battery)
    metrics = compute_all_metrics(actual_prices, result.get_point_forecast().to_numpy())
```

`PerfectForecast` fits the standard interface: `fit()` stores the fold's actual window; `predict()` returns it as a `ForecastResult`. The fold loop creates a new `PerfectForecast(actual_df)` instance per fold — or passes actuals via `predict(covariates=actual_df)`. Either way, no special-casing in the loop.

---

## File change summary

| File | Action |
|---|---|
| `types.py` | New — `BatterySpec`, `PriceTrajectory`, `OptimizationInput` (no internal imports) |
| `data/battery_model.py` | Delete; logic moves to `types.py` |
| `data/optimization_input_trajectory.py` | Delete; replaced by `types.py` |
| `data/forecast_output.py` | Delete |
| `forecast/utils.py` | New — `future_timestamps()` |
| `forecast/models/base.py` | Merge `IForecasterWithCovariates` into `IForecaster`; rename `to_optimization_input()` → `to_single()`; add `to_quantile_scenarios()` |
| `forecast/models/statistical/mstl.py` | Fix typing; use `future_timestamps()`; trim docstring |
| `forecast/models/statistical/sarimax.py` | Fix typing; use `future_timestamps()`; change base to `IForecaster` |
| `forecast/models/statistical/seasonal_naive.py` | Use `future_timestamps()`; trim docstrings |
| `forecast/models/ml/mlforecast_xgboost.py` | Change base to `IForecaster`; `fit()` accepts `pl.DataFrame` only |
| `optimization/battery_optimizer.py` | Delete (broken dict-keyed version) |
| `optimization/vectorized_optimizer.py` | Rename file → `optimization/battery_optimizer.py`; rename class → `BatteryOptimizer`; accept `OptimizationInput` |
| `evaluation/simple_battery_simulator.py` | Delete |
| `evaluation/pnl.py` | New — `greedy_pnl()` + `mip_pnl()` |
| `evaluation/forecast_validator.py` | Remove emojis; lazy matplotlib import; remove battery coupling; fix O(N²) scan |
| `examples/run_walk_forward_backtest.py` | Use new API throughout; remove dead functions |

---

## Implementation order

Each step leaves the repo in a runnable state.

1. `types.py` — new file only, nothing breaks.
2. `forecast/utils.py` — new file only, nothing breaks.
3. `forecast/models/base.py` — add `to_single()` / `to_quantile_scenarios()`; merge interfaces; import from `types.py`.
4. All four forecasters — switch base class, fix typing, use `future_timestamps()`.
5. `optimization/battery_optimizer.py` — new file (rename + constructor change to accept `OptimizationInput`); delete old `battery_optimizer.py` and `vectorized_optimizer.py`.
6. `evaluation/pnl.py` — new file.
7. `evaluation/forecast_validator.py` — remove emojis, decouple battery, fix O(N²).
8. `examples/run_walk_forward_backtest.py` — final wiring to new API.
9. Delete `data/optimization_input_trajectory.py`, `data/forecast_output.py`, `data/battery_model.py`, `evaluation/simple_battery_simulator.py`.
10. Run tests + `python examples/run_walk_forward_backtest.py --backtest-days 1` to verify.
