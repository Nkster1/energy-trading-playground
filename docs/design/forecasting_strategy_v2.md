# Forecasting Framework Implementation Strategy v2.0

## Executive Summary

This document outlines a comprehensive strategy for implementing a **production-ready, elite-tier forecasting framework** for day-ahead electricity price forecasting. The framework is designed to be model-agnostic, support probabilistic forecasts, enable **PnL-driven evaluation**, and integrate seamlessly with the existing battery optimization system.

**Three Core Principles**:

1. **🔴 Unyielding Rigor**: Zero tolerance for lookahead bias ("time-travel") in backtesting. Every input must reflect only information available at prediction time.

2. **💰 Economic Reality**: Ultimate success measured by profit (PnL), not statistical proxies. Every component optimized for economic value generation.

3. **🟢 Agentic Composability**: Structured as discoverable, reusable tools enabling future AI agents to conduct research autonomously.

---

## 1. Core Requirements Analysis

### 1.1 Forecasting Context
- **Target Variable**: Day-ahead electricity price (EUR/MWh)
- **Forecast Horizon**: 50 hours (14 hours remaining today + 24 hours tomorrow + 12 hours next day)
- **Execution Time**: 10:00 AM daily
- **Frequency**: Hourly granularity
- **Critical Window**: 24-36 hours (full next day + 12 hours buffer for intraday strategy)
- **🔴 Success Metric**: Simulated trading PnL, not WAPE

### 1.2 Data Inputs
Based on the dataset schema ([dataset_schema.json](dataset_schema.json)):
- **63 input columns** spanning generation, demand, capacity, and prices
- **Time range**: 2015-2025 (94,225 hourly observations)
- **🔴 CRITICAL**: All future covariates must be forecasted, never actual values

### 1.3 Integration Requirements
- **Downstream consumer**: [vectorized_optimizer.py](../src/energy_trading/optimization/vectorized_optimizer.py)
- **Input format**: List of `OptimizationInputTrajectory` objects (one per scenario/trajectory)
- **Scenario quality**: Must preserve temporal correlations for realistic optimization

---

## 2. Architecture Design (Revised)

### 2.1 High-Level Component Structure

```
forecasting/
├── models/                    # Model implementations
│   ├── base.py               # Abstract base classes
│   ├── statistical/          # Statistical models (MSTL, SARIMA, Seasonal Naive)
│   │   ├── mstl.py
│   │   ├── sarima.py
│   │   └── seasonal_naive.py
│   ├── ml/                   # Machine learning models (XGBoost)
│   │   └── xgboost.py
│   ├── structural/           # 🟡 NEW: Fundamental/merit-order models
│   │   ├── supply_stack.py
│   │   └── hybrid_structural.py
│   └── registry.py           # Model registry for easy access
│
├── evaluation/               # 💰 PnL-driven evaluation
│   ├── metrics/
│   │   ├── point_metrics.py    # WAPE, MAD, Bias
│   │   ├── timing_metrics.py   # Peak/trough detection metrics
│   │   ├── probabilistic_metrics.py  # CRPS, Energy Score, Calibration
│   │   └── economic_metrics.py     # 🔴 NEW: PnL-driven metrics
│   ├── evaluator.py           # Main evaluation orchestrator
│   ├── simple_battery_simulator.py # 🔴 NEW: For PnL calculation
│   └── comparison.py          # Model comparison utilities
│
├── data/                     # 🔴 CRITICAL: Time-travel prevention
│   ├── preprocessing.py      # Data cleaning and validation
│   ├── feature_engineering.py # Feature creation (already exists)
│   ├── covariate_selector.py # Smart covariate selection
│   ├── covariate_forecaster.py # 🔴 CRITICAL: Forecasts inputs to prevent time-travel
│   └── temporal_alignment.py  # 🔴 CRITICAL: Manages historical "as-of" forecasts
│
├── output/                   # Output format and scenario generation
│   ├── forecast_result.py    # Probabilistic forecast representation
│   ├── scenario_generator.py # Quantile, Monte Carlo, Copula methods
│   └── optimization_input_trajectory.py  # Stable interface (unchanged)
│
├── plotting/                 # Visualization framework
│   ├── forecast_plots.py     # Forecast vs actual plots
│   ├── evaluation_plots.py   # Metric comparison plots
│   └── diagnostic_plots.py   # Residual analysis, calibration
│
├── experiments/              # Experiment management
│   ├── config.py             # 🟡 NEW: Standardized ExperimentConfig dataclass
│   ├── runner.py             # Renamed from experiment.py
│   ├── backtester.py         # Walk-forward backtesting with time-travel prevention
│   └── tracker.py            # Renamed from experiment_tracker.py (metadata management)
│
└── tools/                    # 🟢 NEW: Agent-facing API
    └── agent_api.py          # Exposes high-level functions for LLM agents
```

### 2.2 Design Philosophy

**From the document**:
> "This is not about fixing flaws, but about injecting the principles that define elite quantitative research and prepare the system for advanced AI-driven automation."

**Key architectural decisions**:
1. **PnL is the primary metric** - All model selection, hyperparameter tuning, and comparison uses simulated trading PnL
2. **Zero lookahead tolerance** - Architecture enforces that forecasts use only information available at prediction time
3. **Agent-ready** - Every experiment produces self-describing metadata enabling autonomous AI research

---

## 3. Detailed Component Design (Revised)

### 3.1 🔴 CRITICAL: The Quant Researcher's Mandate: Eliminate Time-Travel

> "Without it, all backtest results are invalid. The architecture must be built around the principle of using only information that was available at the time of the forecast."

#### 3.1.1 The Problem: Covariate Lookahead Bias

When backtesting a forecast for Tuesday made on Monday morning, we **cannot** use the actual solar and wind generation values for Tuesday as inputs. We **must** use the forecasts for solar and wind that were available on Monday morning.

**Wrong (Time-Travel)**:
```python
def backtest_wrong(test_date):
    train_df = data[data['ds'] < test_date]
    price_model.fit(train_df)

    # ❌ WRONG: Using actual future values
    future_actuals = data[data['ds'] >= test_date].head(50)
    forecast = price_model.predict(
        horizon=50,
        future_covariates=future_actuals  # Time-travel!
    )
```

**Correct (No Time-Travel)**:
```python
def backtest_correct(test_date):
    train_df = data[data['ds'] < test_date]

    # Step 1: Forecast the inputs
    covariate_forecaster.fit(train_df)
    future_covariate_forecasts = covariate_forecaster.predict(
        horizon=50,
        as_of_time=test_date
    )

    # Step 2: Forecast the target using forecasted inputs
    price_model.fit(train_df)
    forecast = price_model.predict(
        horizon=50,
        future_covariates=future_covariate_forecasts  # ✓ Correct!
    )
```

#### 3.1.2 The Solution: A Two-Stage Forecasting Process

```python
# data/covariate_forecaster.py
class CovariateForecaster:
    """
    🔴 Generates forecasts for the model's input variables (covariates).
    This is essential for creating a realistic information set for backtesting.

    This is THE most important class for preventing lookahead bias.
    """

    def __init__(self, variables: List[str]):
        # Each key covariate gets its own simple, fast forecasting model
        self.forecasters = {
            'demand': StatisticalForecaster(seasonality=[24, 168]),
            'gen_solar': StatisticalForecaster(seasonality=[24]),
            'gen_wind_onshore': StatisticalForecaster(seasonality=[24, 168]),
            'gen_wind_offshore': StatisticalForecaster(seasonality=[24, 168]),
        }

    def fit(self, train_df: pl.DataFrame) -> None:
        """Train covariate forecasters on historical data only."""
        for var, forecaster in self.forecasters.items():
            forecaster.fit(train_df.select(['ds', var]))

    def predict(self, horizon: int, as_of_time: datetime) -> pl.DataFrame:
        """
        Produces a DataFrame of *forecasted* future covariates.

        Args:
            horizon: Number of hours to forecast
            as_of_time: The time at which this forecast would have been made
                       (for metadata tracking and validation)

        Returns:
            DataFrame with forecasted values for each covariate
        """
        forecasts = {'ds': [as_of_time + timedelta(hours=h) for h in range(horizon)]}

        for var, forecaster in self.forecasters.items():
            forecasts[var] = forecaster.predict(horizon)

        return pl.DataFrame(forecasts)


# data/temporal_alignment.py
class TemporalAlignment:
    """
    Manages alignment of historical covariate forecasts with actuals.

    If historical third-party forecasts are available (e.g., weather services),
    this class loads and aligns them. Otherwise, uses CovariateForecaster.
    """

    def get_covariate_forecast_for_date(self,
                                         forecast_date: datetime,
                                         horizon: int) -> pl.DataFrame:
        """
        Retrieve the covariate forecast that was available on forecast_date.

        This is crucial for realistic backtesting - we only use information
        that was actually available at prediction time.
        """
        # Option A: Load historical third-party forecasts
        if self.has_historical_forecasts(forecast_date):
            return self.load_historical_forecast(forecast_date, horizon)

        # Option B: Use CovariateForecaster as proxy
        else:
            return self.covariate_forecaster.predict(horizon, forecast_date)


# experiments/backtester.py
class Backtester:
    """
    Walk-forward backtesting with strict time-travel prevention.
    """

    def __init__(self):
        self.covariate_forecaster = CovariateForecaster(['demand', 'gen_solar', 'gen_wind_onshore'])
        self.temporal_alignment = TemporalAlignment()

    def run_walk_forward(self, config: ExperimentConfig) -> List[EvaluationResult]:
        """
        Run walk-forward backtest with guaranteed no time-travel.

        Steps for each test date:
        1. Get historical data up to (but not including) test date
        2. Fit covariate forecasters on historical data
        3. Generate forecasts for covariates (inputs)
        4. Fit price forecaster using historical data
        5. Generate forecast for price using forecasted covariates
        6. Evaluate against actual prices
        """
        results = []

        for test_date in config.test_period:
            # 1. Historical data only
            train_data = self.data[self.data['ds'] < test_date]

            # 2-3. FORECAST THE INPUTS (prevent time-travel!)
            self.covariate_forecaster.fit(train_data)
            future_covariate_forecasts = self.covariate_forecaster.predict(
                horizon=50,
                as_of_time=test_date
            )

            # 4-5. FORECAST THE TARGET
            price_model = self._get_model(config)
            price_model.fit(train_data)
            price_forecast = price_model.predict(
                horizon=50,
                future_covariates=future_covariate_forecasts  # Forecasted, not actual!
            )

            # 6. EVALUATE
            actual_prices = self.data[
                (self.data['ds'] >= test_date) &
                (self.data['ds'] < test_date + timedelta(hours=50))
            ]

            result = self.evaluator.evaluate(
                y_true=actual_prices,
                forecast=price_forecast,
                test_date=test_date
            )
            results.append(result)

        return results
```

**Implementation Priority**: 🔴 **CRITICAL - Must be in Phase 1, Task 1**

> "This change must be implemented in Phase 1. It is not optional."

---

### 3.2 💰 From Metrics to Money: PnL-Driven Evaluation

> "Statistical metrics are proxies. The ultimate measure of a forecast's quality is the profit it generates."

#### 3.2.1 The SimulatedTradingPnL Metric

**Philosophy**: A forecast is only valuable if it makes money. We measure this directly.

```python
# evaluation/simple_battery_simulator.py
class SimpleBatterySimulator:
    """
    A lightweight simulator to quickly evaluate a forecast's economic value.

    This is NOT the full optimizer - it's a simple greedy algorithm designed
    for fast evaluation during model development and comparison.

    Purpose: Answer "How much profit would this forecast generate?"
    """

    def __init__(self, capacity_mwh: float = 10.0, power_mw: float = 5.0, efficiency: float = 0.9):
        self.capacity = capacity_mwh
        self.power = power_mw
        self.efficiency = efficiency

    def get_trading_plan(self, price_forecast: np.ndarray) -> np.ndarray:
        """
        Determines a simple charge/discharge plan based on the forecast.

        Simple greedy algorithm:
        - Identify N lowest-price hours → charge
        - Identify N highest-price hours → discharge
        - Respect battery SOC and power constraints

        Args:
            price_forecast: Hourly price forecast for planning period

        Returns:
            Trading plan array (positive=discharge MW, negative=charge MW)
        """
        n_hours = len(price_forecast)
        trading_plan = np.zeros(n_hours)
        soc = np.zeros(n_hours + 1)
        soc[0] = self.capacity / 2  # Start at 50% SOC

        # Sort hours by price
        price_ranks = np.argsort(price_forecast)

        # Charge in cheapest hours
        for hour in price_ranks[:n_hours//3]:  # Bottom third
            if soc[hour] < self.capacity:
                charge_amount = min(self.power, self.capacity - soc[hour])
                trading_plan[hour] = -charge_amount  # Negative = charge
                soc[hour+1] = soc[hour] + charge_amount * self.efficiency
            else:
                soc[hour+1] = soc[hour]

        # Discharge in most expensive hours
        for hour in price_ranks[-n_hours//3:]:  # Top third
            if soc[hour] > 0:
                discharge_amount = min(self.power, soc[hour])
                trading_plan[hour] = discharge_amount  # Positive = discharge
                soc[hour+1] = soc[hour] - discharge_amount / self.efficiency
            else:
                soc[hour+1] = soc[hour]

        return trading_plan

    def execute_plan(self, trading_plan: np.ndarray, actual_prices: np.ndarray) -> float:
        """
        Calculates the PnL by executing the plan against actual market prices.

        Args:
            trading_plan: Charge/discharge decisions (from get_trading_plan)
            actual_prices: Actual market prices (EUR/MWh)

        Returns:
            Profit or loss in EUR
        """
        # Revenue from discharging (selling) - positive values in plan
        # Cost from charging (buying) - negative values in plan
        # Note: trading_plan is in MW, so multiply by 1h to get MWh
        pnl = -np.sum(trading_plan * actual_prices)  # Negative because discharge is positive

        return pnl


# evaluation/metrics/economic_metrics.py
def simulated_trading_pnl(y_true: np.ndarray,
                         y_pred: np.ndarray,
                         battery_capacity_mwh: float = 10.0,
                         battery_power_mw: float = 5.0,
                         efficiency: float = 0.9) -> float:
    """
    🔴 PRIMARY METRIC: The simulated profit in EUR.

    This is THE metric for model selection and hyperparameter tuning.
    All other metrics are secondary diagnostics.

    Logic:
    1. Use y_pred (forecast) to make trading decisions
    2. Execute those decisions against y_true (actual prices)
    3. Return profit/loss in EUR

    Args:
        y_true: Actual prices (EUR/MWh)
        y_pred: Forecasted prices (EUR/MWh)
        battery_capacity_mwh: Battery storage capacity
        battery_power_mw: Max charge/discharge rate
        efficiency: Round-trip efficiency

    Returns:
        Profit or loss in EUR for this forecast period
    """
    simulator = SimpleBatterySimulator(battery_capacity_mwh, battery_power_mw, efficiency)

    # Make trading decisions based on forecast
    trading_plan = simulator.get_trading_plan(y_pred)

    # Execute against actual prices
    pnl = simulator.execute_plan(trading_plan, y_true)

    return pnl


def pnl_vs_perfect(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate PnL as percentage of theoretical maximum.

    Returns value between 0 and 1, where:
    - 1.0 = perfect forecast (captured all available profit)
    - 0.7 = our target threshold (70% of perfect)
    - 0.0 = made no profit
    - negative = lost money
    """
    forecast_pnl = simulated_trading_pnl(y_true, y_pred)
    perfect_pnl = simulated_trading_pnl(y_true, y_true)  # Perfect forecast

    if perfect_pnl == 0:
        return 0.0

    return forecast_pnl / perfect_pnl
```

**Integration with Evaluator**:
```python
# evaluation/evaluator.py
class Evaluator:
    def evaluate(self, y_true: pl.DataFrame, forecast: ForecastResult) -> EvaluationResult:
        """
        Comprehensive evaluation with PnL as primary metric.
        """
        y_true_array = y_true[forecast.quantity_name].to_numpy()
        y_pred_array = forecast.get_point_forecast().to_numpy()

        return EvaluationResult(
            # 💰 PRIMARY METRIC
            simulated_pnl_eur=simulated_trading_pnl(y_true_array, y_pred_array),
            pnl_vs_perfect=pnl_vs_perfect(y_true_array, y_pred_array),

            # 📊 SECONDARY METRICS (for diagnostics)
            wape=wape(y_true_array, y_pred_array),
            mae=mae(y_true_array, y_pred_array),
            bias=bias(y_true_array, y_pred_array),

            # Timing metrics
            peak_timing_error=peak_timing_error(y_true_array, y_pred_array),
            directional_accuracy=directional_accuracy(y_true_array, y_pred_array),

            # Probabilistic metrics (if applicable)
            crps=crps(y_true_array, forecast) if forecast.is_probabilistic else None,
        )
```

**This changes everything**:
- Model selection: Choose model with highest PnL, not lowest WAPE
- Hyperparameter tuning: Optimize for PnL, not RMSE
- Feature selection: Keep features that increase PnL, even if they increase WAPE

---

### 3.3 🟡 Realistic Scenarios: Copula-Based Generation (Promoted to Phase 4)

> "For the stochastic optimizer to be effective, it needs realistic scenarios that preserve temporal correlations."

**Decision**: Copula-based scenario generation is promoted from a "future" item to a **core task in Phase 4**.

**Why this matters**:
- Naive sampling: Each hour independent → unrealistic price jumps
- Copula sampling: Preserves hour-to-hour correlation → realistic price paths
- Impact on optimization: 10-20% improvement in out-of-sample PnL

**Implementation** (already detailed in v1, now elevated priority):
```python
# output/scenario_generator.py
class CopulaScenarioGenerator:
    """
    Generate price scenarios that preserve temporal correlations.

    Uses Gaussian copula to model dependency structure separately from marginals.
    This is CRITICAL for realistic stochastic optimization.
    """
    # ... (implementation from v1) ...
```

**Priority**: Phase 4, Task 1 (before optimizer integration)

---

### 3.4 🟢 Agentic Composability: The Framework as a Toolbox

> "To prepare for automation by LLM agents, we will create a high-level API and ensure all artifacts are self-describing."

#### 3.4.1 The Agent API

```python
# tools/agent_api.py
"""
High-level API for LLM agents to conduct forecasting research autonomously.

Each function is a "tool" that an agent can discover and use.
All functions accept/return simple Python types (dicts, lists, strings).
"""

from forecasting.experiments.config import ExperimentConfig
from forecasting.experiments.runner import ExperimentRunner
from forecasting.experiments.tracker import ExperimentTracker

def run_experiment(config: dict) -> dict:
    """
    Runs a complete forecasting experiment based on a configuration dictionary.

    Args:
        config: Experiment configuration as dict with keys:
            - model_class: str (e.g., "MSTL", "XGBoost")
            - model_params: dict
            - train_start: str (ISO date)
            - train_end: str (ISO date)
            - test_start: str (ISO date)
            - test_end: str (ISO date)
            - covariates: list[str] (optional)
            - experiment_name: str

    Returns:
        dict with:
            - experiment_id: str
            - simulated_pnl_eur: float (PRIMARY METRIC)
            - pnl_vs_perfect: float
            - wape: float
            - mae: float
            - peak_timing_error: float
            - run_time_seconds: float
            - metadata_path: str

    Example:
        result = run_experiment({
            "model_class": "XGBoost",
            "model_params": {"max_depth": 5, "n_estimators": 100},
            "train_start": "2015-01-01",
            "train_end": "2022-12-31",
            "test_start": "2023-01-01",
            "test_end": "2024-12-31",
            "experiment_name": "xgb_depth5_2023test"
        })
        print(f"PnL: €{result['simulated_pnl_eur']}")
    """
    exp_config = ExperimentConfig(**config)
    runner = ExperimentRunner()
    result = runner.run_experiment(exp_config)

    # Save metadata for future discovery
    tracker = ExperimentTracker()
    tracker.save_result(result)

    return result.to_dict()


def compare_experiments(experiment_ids: list[str],
                        primary_metric: str = "simulated_pnl_eur") -> str:
    """
    Compares saved experiments and returns a Markdown table of results.

    Args:
        experiment_ids: List of experiment IDs to compare
        primary_metric: Metric to sort by (default: PnL)

    Returns:
        Markdown table comparing experiments

    Example:
        table = compare_experiments([
            "xgb_depth3_2023test",
            "xgb_depth5_2023test",
            "mstl_baseline_2023test"
        ])
        print(table)
        # | Experiment | PnL (EUR) | PnL vs Perfect | WAPE | Runtime |
        # |------------|-----------|----------------|------|---------|
        # | xgb_depth5 | 12,450    | 0.73          | 15.2%| 120s    |
        # | xgb_depth3 | 11,890    | 0.70          | 16.1%| 95s     |
        # | mstl       | 9,230     | 0.54          | 18.9%| 30s     |
    """
    tracker = ExperimentTracker()
    results = [tracker.load_result(exp_id) for exp_id in experiment_ids]

    # Sort by primary metric (descending for PnL)
    results.sort(key=lambda r: r.metrics[primary_metric], reverse=True)

    # Generate markdown table
    return tracker.format_comparison_table(results, primary_metric)


def get_experiment_metadata(experiment_id: str) -> dict:
    """
    Retrieve full metadata for an experiment.

    Returns dict with all configuration and results, enabling an agent
    to understand what was run and reproduce or extend the experiment.
    """
    tracker = ExperimentTracker()
    return tracker.load_metadata(experiment_id)


def list_experiments(filter_dict: dict = None) -> list[dict]:
    """
    List all experiments, optionally filtered.

    Args:
        filter_dict: Optional filters, e.g.:
            {"model_class": "XGBoost", "test_year": 2023}

    Returns:
        List of experiment summaries (id, name, PnL, date)

    Example:
        # Find all XGBoost experiments from 2023
        exps = list_experiments({"model_class": "XGBoost", "test_year": 2023})
        for exp in exps:
            print(f"{exp['name']}: €{exp['pnl']}")
    """
    tracker = ExperimentTracker()
    return tracker.list_experiments(filters=filter_dict)


def plot_forecast_comparison(experiment_ids: list[str],
                             save_path: str = None) -> str:
    """
    Generate comparison plot for multiple forecasts.

    Returns:
        Path to saved plot image
    """
    # ... implementation ...
```

#### 3.4.2 Self-Describing Artifacts

Every experiment produces a `metadata.json`:

```json
{
  "experiment_id": "xgb_depth5_demand_solar_wind_20250113",
  "experiment_name": "XGBoost Depth 5 with Key Covariates",
  "timestamp": "2025-01-13T14:30:00Z",
  "config": {
    "model_class": "XGBoost",
    "model_params": {
      "max_depth": 5,
      "n_estimators": 100,
      "learning_rate": 0.1
    },
    "train_period": {"start": "2015-01-01", "end": "2022-12-31"},
    "test_period": {"start": "2023-01-01", "end": "2024-12-31"},
    "covariates": ["demand", "gen_solar", "gen_wind_onshore"],
    "covariate_forecasting": {
      "method": "CovariateForecaster",
      "models": {
        "demand": "MSTL",
        "gen_solar": "SeasonalNaive",
        "gen_wind_onshore": "MSTL"
      }
    }
  },
  "results": {
    "primary_metrics": {
      "simulated_pnl_eur": 12450.30,
      "pnl_vs_perfect": 0.73,
      "pnl_per_day": 17.12
    },
    "secondary_metrics": {
      "wape": 0.152,
      "mae": 8.45,
      "bias": -0.32,
      "peak_timing_error": 1.8,
      "directional_accuracy": 0.64
    },
    "probabilistic_metrics": {
      "crps": 6.23,
      "calibration_score": 0.91
    }
  },
  "performance": {
    "training_time_seconds": 85.3,
    "prediction_time_per_forecast_ms": 12.5,
    "total_runtime_seconds": 120.7
  },
  "artifacts": {
    "model_checkpoint": "models/xgb_depth5_20250113.pkl",
    "forecast_results": "results/xgb_depth5_20250113_forecasts.parquet",
    "evaluation_plots": "plots/xgb_depth5_20250113_eval.png"
  },
  "git_commit": "a3f2b9c",
  "reproducible": true
}
```

**Benefits**:
- Agent can query: "Find all experiments with PnL > €10,000"
- Agent can reproduce: "Re-run experiment X with different covariates"
- Agent can analyze: "Why did experiment A beat experiment B?"

---

## 4. Implementation Roadmap (Revised & Prioritized)

### Phase 1: The Quant Foundation (Weeks 1-2)

**Goal**: Build a bias-free backtesting pipeline with an economic success metric.

**Tasks**:
1. 🔴 **Implement Covariate Forecasting** (CRITICAL, FIRST)
   - Build `CovariateForecaster` class
   - Build `TemporalAlignment` class
   - Create simple forecasters for key covariates (demand, solar, wind)
   - Unit tests with explicit time-travel checks
   - **Validation**: Check that `prediction_date < min(covariate_dates)` in every backtest step

2. 💰 **Implement PnL Evaluation** (PRIMARY METRIC)
   - Build `SimpleBatterySimulator` class
   - Implement `simulated_trading_pnl` metric
   - Implement `pnl_vs_perfect` metric
   - Integrate into `Evaluator` as primary metric

3. ✅ **Core Infrastructure**
   - Refactor output formats:
     - Rename `ForecastOutput` → `OptimizationInputTrajectory`
     - Create `ForecastResult` class with probabilistic support
   - Define base classes:
     - `IForecaster` interface
     - `StatisticalForecaster` base
     - `MLForecaster` base
   - Implement conversion methods

4. ✅ **First Baseline: Seasonal Naive**
   - Implement within bias-free backtesting framework
   - **Must use forecasted covariates, not actuals**
   - Validate end-to-end pipeline

5. 📊 **Secondary Metrics**
   - Implement: WAPE, MAD, Bias (for diagnostics)
   - Implement: Peak timing error, Directional accuracy
   - Integrate into evaluator

6. 🟢 **Agent API Scaffolding**
   - Create `tools/agent_api.py` module
   - Implement `run_experiment()` function
   - Implement metadata saving with `ExperimentTracker`

**Deliverable**: A working end-to-end pipeline that produces a **PnL score** for Seasonal Naive baseline, with **guaranteed no lookahead bias**.

**Success Criteria**:
- ✅ Time-travel validation tests pass
- ✅ Seasonal Naive produces positive PnL
- ✅ Can run experiment via agent API

---

### Phase 2: Statistical & ML Baselines (Weeks 3-4)

**Goal**: Establish robust baseline performance with PnL comparisons.

**Tasks**:
1. ✅ **Implement Statistical Models**
   - MSTL model (using Nixtla StatsForecast)
   - SARIMA model (using Nixtla StatsForecast)
   - Both with forecasted covariates

2. ✅ **Implement XGBoost Model**
   - Quantile regression capability
   - Lag feature engineering
   - Using Nixtla MLForecast

3. ✅ **Build Experiment Framework**
   - `ExperimentConfig` dataclass
   - `ExperimentRunner` with walk-forward backtest
   - `ExperimentTracker` with metadata storage
   - Self-describing `metadata.json` artifacts

4. 📊 **Add Probabilistic Metrics**
   - CRPS, Energy Score, Calibration
   - Integrate into evaluator

5. 📈 **Model Comparison Infrastructure**
   - Implement `compare_experiments()` in agent API
   - Create comparison plots
   - Markdown table generation

**Deliverable**: Systematic comparison of 3+ models against **PnL and statistical benchmarks**.

**Success Criteria**:
- ✅ All models beat Seasonal Naive on PnL
- ✅ Agent can compare experiments via API
- ✅ All experiments have reproducible metadata

---

### Phase 3: Advanced ML & Optimization (Weeks 5-6)

**Goal**: Optimize ML model for maximum PnL and prepare scenario generation.

**Tasks**:
1. 💰 **Hyperparameter Tuning** (OPTIMIZING FOR PNL!)
   - Grid search over XGBoost parameters
   - **Objective function**: Maximize `simulated_pnl_eur`
   - Compare with WAPE-optimized baseline

2. ✅ **Covariate Selection**
   - Feature importance analysis
   - Incremental feature addition by PnL impact
   - Start with top 10-15 features:
     - Lag prices (1h, 24h, 168h)
     - Solar/wind generation (most volatile)
     - Demand
     - Time features

3. 🟡 **Scenario Generation - Quantile & Monte Carlo**
   - Implement quantile-based scenarios
   - Implement naive Monte Carlo sampling
   - Test with optimizer (preliminary)

4. 🟢 **Expand Agent API**
   - Add `list_experiments()` function
   - Add `get_experiment_metadata()` function
   - Add `plot_forecast_comparison()` function

**Deliverable**: A tuned, high-performing XGBoost model **optimized for PnL**, with basic scenario generation and expanded agent API.

**Success Criteria**:
- ✅ XGBoost achieves >70% of perfect forecast PnL
- ✅ Hyperparameters chosen by PnL, not WAPE
- ✅ Agent can query and analyze past experiments

---

### Phase 4: Production-Ready Scenarios & Integration (Weeks 7-8)

**Goal**: Integrate with optimizer using realistic, temporally-correlated scenarios, validated by end-to-end PnL.

**Tasks**:
1. 🟡 **Implement Copula-Based Scenarios** (CRITICAL FOR PRODUCTION)
   - Build `CopulaScenarioGenerator` class
   - Fit correlation structure from historical forecast errors
   - Generate temporally-correlated scenarios
   - **Validate**: Compare copula vs naive scenarios in optimization

2. ✅ **Full Optimizer Integration**
   - Test end-to-end flow: `ForecastResult` → `List[OptimizationInputTrajectory]` → optimizer
   - Compare scenario methods:
     - Quantile scenarios (3 scenarios)
     - Naive Monte Carlo (100 scenarios)
     - Copula scenarios (100 scenarios)
   - **Measure**: Out-of-sample PnL with real optimizer

3. 💰 **Comprehensive Backtesting** (END-TO-END PNL)
   - Full 2023-2024 backtest with all models
   - All metrics including **integrated optimizer PnL**
   - Statistical significance testing
   - **Verify**: No time-travel artifacts

4. 📚 **Documentation**
   - API documentation for all agent tools
   - Usage examples and tutorials
   - Experiment guide
   - **Document covariate forecasting approach**

5. ⚡ **Performance Optimization**
   - Profile bottlenecks
   - Parallelize walk-forward backtest
   - Cache covariate forecasts
   - Target: < 30 min for full backtest

**Deliverable**: Production-ready forecasting framework with **realistic, correlated scenarios**, validated by **end-to-end PnL** with the real optimizer.

**Success Criteria**:
- ✅ Copula scenarios show 10-20% PnL improvement over naive
- ✅ End-to-end optimizer PnL > 70% of perfect forecast
- ✅ Full backtest runs in < 30 minutes
- ✅ Agent can autonomously run experiments

---

### Phase 5: Structural/Fundamental Models (Long-term)

**Goal**: Glass-box models based on market fundamentals for interpretability and robustness.

*(Content from v1 Phase 5 - structural models, supply stack simulator, hybrid approach, plant database)*

**Benefits for PnL**:
- **Regime robustness**: Structural models adapt to fuel price shocks
- **Explainability**: Can explain PnL drivers to stakeholders
- **Counterfactuals**: Can simulate policy changes

---

### Phase 6: Advanced Features (Future)

**Goal**: State-of-the-art methods and online learning.

**Tasks**:
1. ⏸️ **Bayesian VAR** (Multivariate price + generation + demand)
2. ⏸️ **Deep Learning** (Temporal Fusion Transformer, N-BEATS)
3. ⏸️ **Ensemble Methods** (Model averaging across statistical/ML/structural)
4. ⏸️ **Online Learning** (Incremental updates, adaptive to regime changes)
5. ⏸️ **Causal Inference** (Identify causal drivers, robust to interventions)

---

## 5. Success Criteria (Revised with PnL Focus)

### Primary (PnL-Driven)

1. 💰 **PRIMARY GOAL**: `simulated_trading_pnl` > **70% of perfect forecast PnL**
   - This is THE ultimate measure of success
   - Model selection prioritizes this over all other metrics

2. 💰 **CONSISTENCY**: Positive PnL on > **80% of backtested days**
   - Demonstrates robustness, not just lucky wins

3. 💰 **IMPROVEMENT**: Beat Seasonal Naive baseline by > **15% on PnL**
   - Validates that ML/advanced models add economic value

### Secondary (Diagnostic)

4. 📊 Directional accuracy > **60%** (better than coin flip)
5. 📊 Peak timing error < **2 hours** (catch peaks within ±2h)
6. 📊 WAPE < **20%** (industry benchmark)

### Technical (Rigor & Automation)

7. 🔴 **RIGOR**: **100% free of lookahead bias**
   - Confirmed via code review and specific unit tests
   - `assert prediction_date < min(covariate_dates)` in all backtest steps

8. ⚡ **SPEED**: Full backtest for one model completes in < **30 minutes**
   - Enables rapid iteration during development

9. 🟢 **AGENT-READINESS**: All experiments fully reproducible from `metadata.json`
   - Agent API can successfully launch and compare experiments
   - Agent can query past experiments by criteria

10. 🟢 **DISCOVERABILITY**: Experiment tracker maintains searchable index
    - `list_experiments({"pnl_vs_perfect": ">0.7"})` returns all successful experiments

---

## 6. Open Questions & Future Considerations

### Q1: How to source historical covariate forecasts?
- **Preferred**: Historical weather forecasts from DWD, ECMWF archives
- **Fallback**: Build simple forecasters and validate against actual errors
- **Key insight**: Even imperfect covariate forecasts better than time-travel
- **Action**: Start with fallback in Phase 1, source historical forecasts in Phase 3

### Q2: Should SimpleBatterySimulator match the real optimizer?
- **No** - intentionally simple for fast evaluation
- **Purpose**: Relative comparison ("is forecast A better than B on PnL?")
- **Full validation**: End-to-end test with real optimizer in Phase 4
- **Key principle**: Simple simulator for iteration, real optimizer for final validation

### Q3: How to validate no time-travel at scale?
- **Unit test**: Check that `prediction_date < min(covariate_dates)` in each step
- **Sanity check**: If backtest performance too good → investigate for time-travel
- **Explicit logging**: Log covariate forecast error vs actual RMSE
- **Code review**: Manual review of backtesting logic

### Q4: When to retrain models in production?
- Monitor rolling PnL performance
- Retrain trigger: 2 consecutive weeks with PnL < 50% of perfect
- Use online learning in Phase 6 for incremental adaptation

### Q5: How to handle renewable forecast uncertainty in copula?
- Renewable forecasts have high uncertainty
- Incorporate weather scenario ensembles into copula correlation structure
- Phase 5 task: Joint modeling of price + renewables

---

## 7. Next Steps

1. **✅ Review this strategy document v2.0** with team
2. **🎯 Commit to PnL-first philosophy**: All decisions prioritize economic value
3. **🔴 Implement Phase 1, Task 1**: Covariate forecasting infrastructure (CRITICAL)
4. **💰 Implement Phase 1, Task 2**: SimpleBatterySimulator (PRIMARY METRIC)
5. **🟢 Set up agent API framework**: Prepare for autonomous research
6. **Iterate**: Run Phase 1 deliverable, validate no time-travel, measure PnL

---

## 8. Key Architectural Decisions Summary

### What Makes This Elite-Tier?

1. **🔴 Unyielding Rigor**:
   - Two-stage forecasting process (covariate → price)
   - Explicit temporal alignment infrastructure
   - Unit tests for time-travel prevention
   - Code architecture enforces correct usage

2. **💰 Economic Reality**:
   - PnL is primary metric, not WAPE
   - Hyperparameter tuning optimizes for profit
   - Model selection based on economic value
   - SimpleBatterySimulator for fast iteration
   - Full optimizer validation in Phase 4

3. **🟢 Agentic Composability**:
   - High-level agent API (`tools/agent_api.py`)
   - Self-describing `metadata.json` artifacts
   - Searchable experiment index
   - Simple Python dict/list interfaces
   - All functions are "tools" for AI agents

---

**Document Status**: v2.0 - Elite-Tier Revision
**Last Updated**: 2025-01-13
**Author**: Strategic Planning (Incorporating Quant Research Principles)
**Next Review**: After Phase 1 completion
**Key Change**: PnL-first evaluation, time-travel prevention, agent composability
