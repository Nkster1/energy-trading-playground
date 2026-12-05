# Forecasting Framework Implementation Strategy

## Executive Summary

This document outlines a comprehensive strategy for implementing a production-ready forecasting framework for day-ahead electricity price forecasting. The framework is designed to be model-agnostic, support probabilistic forecasts, enable rigorous evaluation, and integrate seamlessly with the existing battery optimization system.

---

## 1. Core Requirements Analysis

### 1.1 Forecasting Context
- **Target Variable**: Day-ahead electricity price (EUR/MWh)
- **Forecast Horizon**: 50 hours (14 hours remaining today + 24 hours tomorrow + 12 hours next day)
- **Execution Time**: 10:00 AM daily
- **Frequency**: Hourly granularity
- **Critical Window**: 24-36 hours (full next day + 12 hours buffer for intraday strategy)

### 1.2 Data Inputs
Based on the dataset schema ([dataset_schema.json](dataset_schema.json)):
- **63 input columns** spanning generation, demand, capacity, and prices
- **Time range**: 2015-2025 (94,225 hourly observations)
- **Key features**:
  - Generation by technology (biomass, lignite, coal, gas, nuclear, hydro, solar, wind)
  - Demand (load)
  - Installed capacity by technology
  - Historical prices

### 1.3 Integration Requirements
- **Downstream consumer**: [vectorized_optimizer.py](../src/energy_trading/optimization/vectorized_optimizer.py)
- **Input format**: List of `OptimizationInputTrajectory` objects (one per scenario/trajectory)
- **Current structure**: Simple dataclass with `forecast_df`, `freq`, `quantity_name`
- **Important**: The `OptimizationInputTrajectory` class (currently named `ForecastOutput`) should remain structurally unchanged as it serves as the common interface between forecasting and optimization

---

## 2. Architecture Design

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
│   └── registry.py           # Model registry for easy access
│
├── evaluation/               # Evaluation metrics and comparison
│   ├── metrics/
│   │   ├── point_metrics.py    # WAPE, MAD, Bias
│   │   ├── timing_metrics.py   # Peak/trough detection metrics
│   │   └── probabilistic_metrics.py  # CRPS, Energy Score, Calibration
│   ├── evaluator.py           # Main evaluation orchestrator
│   └── comparison.py          # Model comparison utilities
│
├── data/                     # Data preprocessing and feature engineering
│   ├── preprocessing.py      # Data cleaning and validation
│   ├── feature_engineering.py # Feature creation (already exists)
│   ├── covariate_selector.py # Smart covariate selection
│   ├── covariate_forecaster.py # Forecast future covariates (avoid time-travel!)
│   └── temporal_alignment.py  # Align historical covariate forecasts with actuals
│
├── output/                   # Output format and scenario generation
│   ├── forecast_result.py    # Probabilistic forecast representation
│   ├── scenario_generator.py # Convert ForecastResult → List[OptimizationInputTrajectory]
│   └── optimization_input_trajectory.py  # Rename of current forecast_output.py (kept as-is)
│
├── plotting/                 # Visualization framework
│   ├── forecast_plots.py     # Forecast vs actual plots
│   ├── evaluation_plots.py   # Metric comparison plots
│   ├── diagnostic_plots.py   # Residual analysis, calibration
│   └── comparison_plots.py   # Multi-model comparison
│
└── experiments/              # Experiment management
    ├── experiment.py         # Experiment configuration and runner
    ├── backtester.py         # Walk-forward backtesting
    └── experiment_tracker.py # Results storage and retrieval
```

---

## 3. Detailed Component Design

### 3.1 Output Format Design

**Separation of Concerns**: We separate the internal forecast representation from the optimizer interface.

#### 3.1.1 OptimizationInputTrajectory (unchanged)

**Current class** (to be renamed from `ForecastOutput`):
```python
@dataclass(frozen=True)
class OptimizationInputTrajectory:
    """
    A single deterministic price trajectory for optimization.
    This is the stable interface between forecasting and optimization.

    NOTE: Keep this class structure unchanged - it serves as the common interface.
    """
    forecast_df: pl.DataFrame  # Must have columns: ds, {quantity_name}
    freq: str
    quantity_name: str  # e.g., "price"
```

**Key principle**: This class stays simple and unchanged. It represents one deterministic scenario.

#### 3.1.2 ForecastResult (new)

**New class** for rich forecast representation:
```python
@dataclass(frozen=True)
class ForecastResult:
    """
    Rich representation of a forecast, supporting probabilistic outputs.
    This is the internal format used by forecasting models and evaluation.
    """

    # Core forecast data
    forecast_df: pl.DataFrame  # Columns: ds, point_forecast, [optional: quantiles/samples]
    freq: str
    quantity_name: str

    # Probabilistic information
    forecast_type: ForecastType  # Enum: POINT, QUANTILE, SAMPLE
    quantile_levels: Optional[List[float]] = None  # e.g., [0.05, 0.25, 0.5, 0.75, 0.95]
    n_samples: Optional[int] = None  # Number of Monte Carlo samples

    # Metadata
    model_name: str = "unknown"
    forecast_time: datetime = field(default_factory=datetime.now)
    horizon: int = 0

    # Methods for accessing forecast
    def get_point_forecast(self) -> pl.Series:
        """Get point forecast (median for probabilistic, direct for point)."""
        ...

    def get_quantile(self, q: float) -> pl.Series:
        """Get specific quantile forecast."""
        ...

    def get_samples(self, n: int) -> List[pl.Series]:
        """Generate sample trajectories."""
        ...

    # Conversion to optimizer format
    def to_optimization_inputs(self,
                                scenario_method: str = "quantile",
                                n_scenarios: int = 3) -> List[OptimizationInputTrajectory]:
        """
        Convert probabilistic forecast to list of deterministic scenarios.

        Args:
            scenario_method: "quantile", "sample", or "copula"
            n_scenarios: Number of scenarios to generate

        Returns:
            List of OptimizationInputTrajectory objects (one per scenario)
        """
        ...
```

**Key decisions**:
1. **ForecastResult** is used internally by forecasting models and evaluation
2. **OptimizationInputTrajectory** remains the stable interface to optimization
3. Conversion happens via `to_optimization_inputs()` method
4. This allows us to evolve forecasting capabilities without changing optimizer

---

### 3.2 Model Base Classes

**Design Principle**: Model-agnostic framework using abstract interfaces.

```python
class IForecaster(abc.ABC):
    """Base interface for all forecasting models."""

    @abc.abstractmethod
    def fit(self, train_df: pl.DataFrame, covariates: Optional[List[str]] = None) -> None:
        """Train the model on historical data."""
        ...

    @abc.abstractmethod
    def predict(self, horizon: int, future_covariates: Optional[pl.DataFrame] = None) -> ForecastResult:
        """Generate forecast with specified horizon."""
        ...

    @property
    @abc.abstractmethod
    def supports_probabilistic(self) -> bool:
        """Whether model supports probabilistic forecasts."""
        ...

    @property
    @abc.abstractmethod
    def requires_covariates(self) -> bool:
        """Whether model requires exogenous variables."""
        ...


class StatisticalForecaster(IForecaster):
    """Base class for statistical models (MSTL, SARIMA, Seasonal Naive)."""

    def __init__(self, seasonality: List[int] = [24, 168]):  # Daily, weekly
        self.seasonality = seasonality
        ...


class MLForecaster(IForecaster):
    """Base class for ML models (XGBoost, Neural Networks)."""

    def __init__(self, covariates: List[str], lag_features: bool = True):
        self.covariates = covariates
        self.lag_features = lag_features
        ...
```

---

### 3.3 Critical Design Decision: Avoiding the "Time-Travel" Problem

**⚠️ CRITICAL**: The single most important implementation detail for realistic backtesting.

#### The Problem: Covariate Time-Travel

When forecasting prices at 10:00 AM today for tomorrow, we **do not know** the actual values of covariates (solar generation, wind generation, demand) for tomorrow. Using historical actuals for future covariates in backtesting creates "time-travel" and produces wildly optimistic performance metrics.

**Example of the problem**:
```python
# WRONG: Using actual future values (time-travel!)
def predict_wrong(self, horizon: int) -> ForecastResult:
    future_covariates = self.data.tail(horizon)  # Actual future values
    return self.model.predict(future_covariates)  # Unrealistically good!

# CORRECT: Using forecasted future values
def predict_correct(self, horizon: int) -> ForecastResult:
    future_covariates = self.covariate_forecaster.predict(horizon)  # Forecasts
    return self.model.predict(future_covariates)  # Realistic!
```

#### The Solution: Forecasted Covariates

**Architecture**:
```python
class CovariateForecaster:
    """
    Forecasts future values of exogenous variables.

    These forecasts are what would have been available at prediction time,
    preventing time-travel in backtesting.
    """

    def __init__(self, variables: List[str]):
        # One forecaster per covariate (can be simple models)
        self.forecasters = {
            'gen_solar': StatisticalForecaster(seasonality=[24]),
            'gen_wind_onshore': StatisticalForecaster(seasonality=[24, 168]),
            'demand': StatisticalForecaster(seasonality=[24, 168]),
            # etc.
        }

    def fit(self, train_df: pl.DataFrame) -> None:
        """Train covariate forecasters on historical data."""
        for var, forecaster in self.forecasters.items():
            forecaster.fit(train_df[var])

    def predict(self, horizon: int, as_of_date: datetime) -> pl.DataFrame:
        """
        Generate covariate forecasts as they would have been available.

        Args:
            horizon: Number of hours to forecast
            as_of_date: Date for which forecast is being made (for alignment)

        Returns:
            DataFrame with forecasted covariate values
        """
        forecasts = {}
        for var, forecaster in self.forecasters.items():
            forecasts[var] = forecaster.predict(horizon)
        return pl.DataFrame(forecasts)


class TemporalAlignment:
    """
    Manages alignment of historical covariate forecasts with actuals.

    If historical third-party forecasts are available (e.g., from weather services),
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
        ...
```

**Integration with Backtester**:
```python
class ExperimentRunner:
    def run_experiment(self, config: ExperimentConfig) -> ExperimentResult:
        results = []

        for test_date in test_dates:
            # Get historical data up to (but not including) test_date
            train_df = data[data['ds'] < test_date]

            # Fit covariate forecaster on training data
            covariate_forecaster.fit(train_df)

            # Generate forecasts for covariates (what we would have known)
            future_covariates = covariate_forecaster.predict(
                horizon=50,
                as_of_date=test_date
            )

            # Now forecast price using forecasted (not actual!) covariates
            price_forecast = model.predict(
                horizon=50,
                future_covariates=future_covariates  # Forecasted, not actual!
            )

            # Evaluate against actual prices
            actual_prices = data[data['ds'] >= test_date].head(50)
            results.append(evaluator.evaluate(actual_prices, price_forecast))

        return aggregate_results(results)
```

**Data Requirements**:
1. **Option A** (Preferred): Source historical third-party forecasts for key drivers
   - Weather forecast archives (solar, wind)
   - Load forecast archives (TSO forecasts)
   - Store in `data/historical_forecasts/`

2. **Option B** (Fallback): Build simple forecasters for each covariate
   - Use seasonal models (MSTL, Seasonal Naive)
   - Train on rolling window
   - Accept that these are imperfect proxies

**Implementation Priority**: 🔴 **CRITICAL - Must be in Phase 1**

This is not optional - without this, all backtest results will be meaningless.

---

### 3.4 Evaluation Framework

#### 3.4.1 Metric Categories

**1. Point Metrics** (Standard forecasting accuracy)
```python
def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Absolute Percentage Error."""
    return np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true))

def mad(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Deviation."""
    return np.mean(np.abs(y_true - y_pred))

def bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean forecast bias."""
    return np.mean(y_pred - y_true)
```

**2. Timing Metrics** (Critical for battery trading)

These metrics measure how well the model captures peak/trough timing:

```python
def peak_timing_error(y_true: np.ndarray, y_pred: np.ndarray, window_hours: int = 24) -> float:
    """
    Measures time offset between predicted and actual price peaks.

    Logic:
    - Identify top 10% of hours as "peak hours"
    - Calculate how many hours offset predicted peaks are from actual peaks
    - Lower is better (0 = perfect timing)
    """
    actual_peaks = get_top_percentile_indices(y_true, 0.1)
    pred_peaks = get_top_percentile_indices(y_pred, 0.1)

    timing_errors = []
    for actual_peak in actual_peaks:
        closest_pred_peak = min(pred_peaks, key=lambda x: abs(x - actual_peak))
        timing_errors.append(abs(closest_pred_peak - actual_peak))

    return np.mean(timing_errors)


def trough_timing_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Same as peak_timing_error but for troughs (bottom 10%)."""
    ...


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Measures accuracy of price movement direction (up/down).
    Critical for buy/sell decisions.

    Returns fraction of correct direction predictions (0-1).
    """
    true_diff = np.diff(y_true)
    pred_diff = np.diff(y_pred)
    return np.mean(np.sign(true_diff) == np.sign(pred_diff))


def arbitrage_opportunity_capture(y_true: np.ndarray, y_pred: np.ndarray,
                                   threshold_eur: float = 50) -> float:
    """
    Measures how well model identifies profitable arbitrage opportunities.

    Logic:
    - Identify hours where price spread > threshold (actual arbitrage opportunities)
    - Check if model predicted high spread at same times
    - Return recall score for arbitrage opportunities
    """
    ...


def simulated_trading_pnl(y_true: np.ndarray, y_pred: np.ndarray,
                          battery_capacity_mwh: float = 10.0,
                          battery_power_mw: float = 5.0,
                          efficiency: float = 0.9) -> float:
    """
    **CRITICAL METRIC**: Direct measure of economic value.

    Simulates battery trading using forecast to make decisions, actual prices for execution.

    Logic:
    1. Use y_pred to determine optimal charge/discharge schedule
    2. Execute this schedule against y_true (actual prices)
    3. Return profit/loss in EUR

    This is the ultimate test: "How much money would this forecast make?"

    Args:
        y_true: Actual prices (EUR/MWh)
        y_pred: Forecasted prices (EUR/MWh)
        battery_capacity_mwh: Battery storage capacity
        battery_power_mw: Max charge/discharge rate
        efficiency: Round-trip efficiency

    Returns:
        Profit or loss in EUR for this forecast period
    """
    from energy_trading.evaluation.simple_battery_simulator import SimpleBatterySimulator

    # Use forecast to make trading decisions
    simulator = SimpleBatterySimulator(
        capacity_mwh=battery_capacity_mwh,
        power_mw=battery_power_mw,
        efficiency=efficiency
    )

    # Determine optimal trading strategy based on forecast
    trading_schedule = simulator.optimize_schedule(y_pred)

    # Execute strategy against actual prices
    pnl = simulator.execute_schedule(trading_schedule, y_true)

    return pnl
```

**3. Probabilistic Metrics**

```python
def crps(y_true: float, forecast_quantiles: Dict[float, float]) -> float:
    """Continuous Ranked Probability Score."""
    ...

def energy_score(y_true: np.ndarray, forecast_samples: np.ndarray) -> float:
    """Multivariate energy score for joint distribution evaluation."""
    ...

def calibration_score(y_true: np.ndarray, forecast_quantiles: np.ndarray,
                     quantile_levels: List[float]) -> Dict[float, float]:
    """
    Check if quantiles are properly calibrated.
    E.g., 10% quantile should have 10% of actuals below it.
    """
    ...
```

**4. Economic Value Metrics** (Direct profit measurement)

```python
class SimpleBatterySimulator:
    """
    Lightweight battery simulator for evaluating forecast economic value.

    This is NOT the full optimizer - it's a simple greedy algorithm for evaluation.
    Purpose: Quickly estimate "How much profit would this forecast generate?"
    """

    def __init__(self, capacity_mwh: float, power_mw: float, efficiency: float):
        self.capacity = capacity_mwh
        self.power = power_mw
        self.efficiency = efficiency

    def optimize_schedule(self, price_forecast: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Determine charge/discharge schedule based on forecasted prices.

        Uses simple greedy algorithm:
        - Charge during lowest price hours
        - Discharge during highest price hours
        - Respect battery constraints

        Returns:
            dict with 'charge' and 'discharge' arrays (MW)
        """
        n_hours = len(price_forecast)
        soc = np.zeros(n_hours + 1)  # State of charge
        charge = np.zeros(n_hours)
        discharge = np.zeros(n_hours)

        # Simple greedy: charge when price < median, discharge when price > median
        median_price = np.median(price_forecast)

        for h in range(n_hours):
            if price_forecast[h] < median_price and soc[h] < self.capacity:
                # Charge
                charge_amount = min(self.power, self.capacity - soc[h])
                charge[h] = charge_amount
                soc[h+1] = soc[h] + charge_amount * self.efficiency
            elif price_forecast[h] > median_price and soc[h] > 0:
                # Discharge
                discharge_amount = min(self.power, soc[h])
                discharge[h] = discharge_amount
                soc[h+1] = soc[h] - discharge_amount / self.efficiency
            else:
                soc[h+1] = soc[h]

        return {'charge': charge, 'discharge': discharge}

    def execute_schedule(self,
                         schedule: Dict[str, np.ndarray],
                         actual_prices: np.ndarray) -> float:
        """
        Execute trading schedule against actual prices.

        Args:
            schedule: Charge/discharge decisions from optimize_schedule()
            actual_prices: Actual market prices (EUR/MWh)

        Returns:
            Profit or loss in EUR
        """
        charge = schedule['charge']
        discharge = schedule['discharge']

        # Revenue from discharging (selling)
        revenue = np.sum(discharge * actual_prices)

        # Cost from charging (buying)
        cost = np.sum(charge * actual_prices)

        # Net profit
        pnl = revenue - cost

        return pnl
```

**Why this metric is critical**:
- **Direct business value**: Answers "Would this forecast make us money?"
- **Realistic**: Accounts for battery constraints (can't arbitrage every price spike)
- **Comparable**: Can compare different forecasts on equal footing
- **Interpretable**: EUR profit is easy to understand and communicate

**Integration with evaluation**:
```python
def evaluate_forecast_value(y_true: np.ndarray,
                            y_pred: np.ndarray) -> Dict[str, float]:
    """Comprehensive evaluation including economic value."""

    return {
        # Traditional metrics
        'wape': wape(y_true, y_pred),
        'mae': mae(y_true, y_pred),

        # Timing metrics
        'peak_timing_error': peak_timing_error(y_true, y_pred),
        'directional_accuracy': directional_accuracy(y_true, y_pred),

        # Economic value (CRITICAL)
        'simulated_pnl_eur': simulated_trading_pnl(y_true, y_pred),
        'pnl_vs_perfect_forecast': simulated_trading_pnl(y_true, y_pred) /
                                    simulated_trading_pnl(y_true, y_true),  # % of theoretical max
    }
```

---

#### 3.4.2 Evaluation Windows

```python
@dataclass
class EvaluationWindow:
    """Defines which hours to evaluate."""
    name: str
    offset_hours: int  # From forecast time
    length_hours: int

    # Preset windows
    CRITICAL_24H = EvaluationWindow("Critical 24h", 14, 24)  # Next full day
    EXTENDED_36H = EvaluationWindow("Extended 36h", 14, 36)  # With buffer
    FULL_HORIZON = EvaluationWindow("Full Horizon", 0, 50)   # All forecast


class Evaluator:
    """Main evaluation orchestrator."""

    def evaluate(self,
                 y_true: pl.DataFrame,
                 forecast: ForecastResult,
                 windows: List[EvaluationWindow],
                 metrics: List[Metric]) -> EvaluationResult:
        """
        Evaluate forecast against actuals for specified windows and metrics.

        Returns structured results with metrics computed for each window.
        """
        ...
```

---

### 3.4 Scenario Generation from Probabilistic Forecasts

**Problem**: Optimizer needs multiple deterministic scenarios (`List[OptimizationInputTrajectory]`), but model produces probabilistic forecast (`ForecastResult`).

**Solution**: Scenario generation methods convert `ForecastResult` → `List[OptimizationInputTrajectory]`.

1. **Quantile-based scenarios** (Simple, fast)
```python
def quantile_scenarios(forecast: ForecastResult,
                       quantiles: List[float] = [0.1, 0.5, 0.9]) -> List[OptimizationInputTrajectory]:
    """
    Create scenarios from quantile forecasts.
    E.g., pessimistic (q10), median (q50), optimistic (q90).
    """
    scenarios = []
    for q in quantiles:
        scenario_df = pl.DataFrame({
            'ds': forecast.forecast_df['ds'],
            forecast.quantity_name: forecast.get_quantile(q)
        })
        scenarios.append(OptimizationInputTrajectory(
            forecast_df=scenario_df,
            freq=forecast.freq,
            quantity_name=forecast.quantity_name
        ))
    return scenarios
```

2. **Monte Carlo sampling** (More realistic joint distribution)
```python
def sample_scenarios(forecast: ForecastResult,
                     n_scenarios: int = 100) -> List[OptimizationInputTrajectory]:
    """
    Generate samples from probabilistic forecast.
    For XGBoost: use quantile regression to build empirical distribution, then sample.
    For SARIMA: use model residuals to generate samples.
    """
    scenarios = []
    for i in range(n_scenarios):
        sample = forecast.get_samples(1)[0]  # Get one sample trajectory
        scenario_df = pl.DataFrame({
            'ds': forecast.forecast_df['ds'],
            forecast.quantity_name: sample
        })
        scenarios.append(OptimizationInputTrajectory(
            forecast_df=scenario_df,
            freq=forecast.freq,
            quantity_name=forecast.quantity_name
        ))
    return scenarios
```

3. **Copula-based sampling** (Advanced, preserves temporal correlation)
```python
def copula_scenarios(forecast: ForecastResult,
                     n_scenarios: int = 100) -> List[OptimizationInputTrajectory]:
    """
    Use Gaussian copula to preserve temporal correlations in scenarios.
    More realistic for multi-hour optimization.
    """
    ...
```

**These methods are encapsulated in `ForecastResult.to_optimization_inputs()`**

#### 3.5.1 Enhanced Scenario Generation: Copula-Based Sampling

**Problem with naive sampling**: Independent sampling of each hour ignores temporal correlation. Real prices are highly autocorrelated - a high price at hour t usually means higher probability of high price at hour t+1. Ignoring this leads to unrealistic scenarios and suboptimal optimization.

**Solution**: Use copula-based sampling to preserve temporal dependencies.

**Implementation**:
```python
from scipy.stats import norm
from scipy.linalg import cholesky
import numpy as np

class CopulaScenarioGenerator:
    """
    Generate price scenarios that preserve temporal correlations.

    Uses Gaussian copula to model dependency structure separately from marginals.
    """

    def __init__(self):
        self.correlation_matrix = None

    def fit(self, historical_residuals: np.ndarray):
        """
        Estimate correlation structure from historical forecast errors.

        Args:
            historical_residuals: Shape (n_forecasts, n_hours)
                Historical forecast errors for learning correlations
        """
        # Estimate empirical correlation matrix
        self.correlation_matrix = np.corrcoef(historical_residuals.T)

        # Ensure positive definite (numerical stability)
        eigenvalues = np.linalg.eigvals(self.correlation_matrix)
        if np.any(eigenvalues <= 0):
            # Add small ridge
            self.correlation_matrix += np.eye(len(self.correlation_matrix)) * 1e-6

    def generate_scenarios(self,
                          forecast: ForecastResult,
                          n_scenarios: int = 100) -> List[OptimizationInputTrajectory]:
        """
        Generate correlated scenarios using Gaussian copula.

        Steps:
        1. Get marginal distributions from forecast (quantile forecasts)
        2. Generate correlated normal samples using correlation matrix
        3. Transform to price scenarios via inverse CDF
        """
        n_hours = len(forecast.forecast_df)
        scenarios = []

        # Cholesky decomposition for efficient sampling
        L = cholesky(self.correlation_matrix, lower=True)

        for i in range(n_scenarios):
            # Generate correlated standard normal samples
            z = np.random.standard_normal(n_hours)
            correlated_z = L @ z  # Apply correlation structure

            # Transform to uniform [0,1] via standard normal CDF
            u = norm.cdf(correlated_z)

            # Transform to prices via inverse CDF of marginal distributions
            scenario_prices = []
            for h, u_h in enumerate(u):
                # Get price quantiles for this hour from forecast
                q_low = forecast.get_quantile_for_hour(h, 0.1)
                q_med = forecast.get_quantile_for_hour(h, 0.5)
                q_high = forecast.get_quantile_for_hour(h, 0.9)

                # Interpolate to get price for this percentile
                if u_h < 0.5:
                    price = q_low + (q_med - q_low) * (u_h / 0.5)
                else:
                    price = q_med + (q_high - q_med) * ((u_h - 0.5) / 0.5)

                scenario_prices.append(price)

            # Create OptimizationInputTrajectory
            scenario_df = pl.DataFrame({
                'ds': forecast.forecast_df['ds'],
                forecast.quantity_name: scenario_prices
            })
            scenarios.append(OptimizationInputTrajectory(
                forecast_df=scenario_df,
                freq=forecast.freq,
                quantity_name=forecast.quantity_name
            ))

        return scenarios
```

**Why this matters for optimization**:
- **Realistic arbitrage opportunities**: Scenarios don't show impossible price patterns
- **Better risk assessment**: Correlation affects portfolio risk (Value-at-Risk)
- **Improved decisions**: Optimizer makes choices robust to realistic price paths

**When to use**:
- Start with quantile scenarios (Phase 1-2): Simple, interpretable
- Add Monte Carlo (Phase 3): More scenarios, still independent
- Add Copula (Phase 4): Production-ready, realistic correlations

**Recommendation**: Implement copula sampling as priority in Phase 4, not Phase 5. It's critical for stochastic optimization quality.

---

### 3.5 Plotting Framework

**Design Principle**: Reuse existing plot utilities ([plot_utils.py](../src/energy_trading/plot/plot_utils.py)), extend for forecasts.

```python
# forecast_plots.py
def plot_forecast_vs_actual(
    forecast: ForecastResult,
    actual: pl.DataFrame,
    evaluation_window: Optional[EvaluationWindow] = None
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot forecast against actuals with confidence intervals.

    - Line plot: actual (black), forecast (blue)
    - Shaded areas: quantile ranges (if probabilistic)
    - Highlights: peak/trough hours
    - Vertical line: evaluation window boundaries
    """
    ...


def plot_residual_analysis(
    forecast: ForecastResult,
    actual: pl.DataFrame
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Diagnostic plots for residual analysis.

    - Residuals over time
    - Residual histogram + normal fit
    - Residual autocorrelation (ACF)
    - Residuals vs hour of day (seasonal patterns)
    """
    ...


def plot_calibration_curve(
    forecasts: List[ForecastResult],
    actuals: pl.DataFrame,
    quantile_levels: List[float]
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Calibration curve for probabilistic forecasts.

    - X-axis: nominal quantile level
    - Y-axis: empirical coverage
    - Perfect calibration: y=x diagonal
    """
    ...


# comparison_plots.py
def plot_model_comparison(
    evaluation_results: Dict[str, EvaluationResult],
    metric: str = "wape"
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Bar chart comparing models across metrics.

    - X-axis: models
    - Y-axis: metric value
    - Color coding: better/worse than baseline
    """
    ...


def plot_forecast_comparison_timeline(
    forecasts: Dict[str, ForecastResult],
    actual: pl.DataFrame,
    window: EvaluationWindow
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Multiple forecasts vs actual on same timeline.
    Useful for comparing model behaviors.
    """
    ...
```

---

### 3.6 Experiment Management

**Problem**: Need to run many experiments (different models, hyperparameters, covariates) and track results.

**Solution**: Lightweight experiment framework.

```python
@dataclass
class ExperimentConfig:
    """Configuration for a forecasting experiment."""

    # Model
    model_class: Type[IForecaster]
    model_params: Dict[str, Any]

    # Data
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime
    covariates: Optional[List[str]] = None

    # Evaluation
    evaluation_windows: List[EvaluationWindow] = field(default_factory=lambda: [
        EvaluationWindow.CRITICAL_24H,
        EvaluationWindow.EXTENDED_36H
    ])
    metrics: List[str] = field(default_factory=lambda: [
        "wape", "mad", "bias", "peak_timing_error", "directional_accuracy"
    ])

    # Probabilistic
    generate_scenarios: bool = True
    n_scenarios: int = 10

    # Metadata
    experiment_name: str = ""
    description: str = ""


class ExperimentRunner:
    """Runs forecasting experiments with walk-forward backtesting."""

    def run_experiment(self, config: ExperimentConfig) -> ExperimentResult:
        """
        Run single experiment with specified configuration.

        Steps:
        1. Load and preprocess data
        2. Initialize model
        3. Walk-forward backtest:
           - For each day in test period:
             - Train on expanding window
             - Generate 50h forecast
             - Evaluate on critical windows
        4. Aggregate results
        5. Save to disk
        """
        ...

    def run_experiment_batch(self, configs: List[ExperimentConfig]) -> List[ExperimentResult]:
        """Run multiple experiments in parallel."""
        ...


class ExperimentTracker:
    """Stores and retrieves experiment results."""

    def __init__(self, results_dir: Path = Path("experiments/results")):
        self.results_dir = results_dir

    def save_result(self, result: ExperimentResult) -> None:
        """Save result to parquet + JSON metadata."""
        ...

    def load_result(self, experiment_name: str) -> ExperimentResult:
        """Load result from disk."""
        ...

    def compare_experiments(self, experiment_names: List[str]) -> pd.DataFrame:
        """Load and compare multiple experiments."""
        ...
```

---

## 4. Implementation Roadmap

### Phase 1: Foundation (Week 1-2)
**Goal**: Core infrastructure and simple baseline

**Tasks**:
1. 🔴 **CRITICAL: Covariate forecasting infrastructure**
   - Implement `CovariateForecaster` class
   - Implement `TemporalAlignment` for historical forecast alignment
   - Create simple forecasters for key covariates (demand, solar, wind)
   - Unit tests with explicit time-travel checks
   - **This must be done first - all backtest results depend on this**

2. ✅ **Output format refactoring**
   - Rename `ForecastOutput` → `OptimizationInputTrajectory`
   - Create new `ForecastResult` class with probabilistic support
   - Implement conversion methods (`to_optimization_inputs()`)
   - Unit tests

3. ✅ **Base classes**
   - `IForecaster` interface
   - `StatisticalForecaster` base
   - `MLForecaster` base

4. ✅ **First baseline model**
   - Seasonal Naive (simplest possible)
   - Validates entire pipeline end-to-end
   - **Must use forecasted covariates, not actuals**

5. ✅ **Point metrics**
   - WAPE, MAD, Bias
   - Simple evaluator

6. ✅ **SimpleBatterySimulator** (Economic value metric)
   - Implement simple greedy trading simulator
   - Add `simulated_trading_pnl` metric
   - Integrate into evaluator

7. ✅ **Basic plotting**
   - Forecast vs actual line plot
   - Reuse existing utilities

**Deliverable**: Working end-to-end pipeline with Seasonal Naive baseline.

---

### Phase 2: Statistical Models (Week 3-4)
**Goal**: Proven statistical baselines

**Tasks**:
1. ✅ **MSTL model** (using Nixtla StatsForecast)
   - Daily + weekly seasonality
   - No covariates
   - Wrapper around `statsforecast.models.MSTL`

2. ✅ **SARIMA model** (using Nixtla StatsForecast)
   - Daily + weekly seasonality
   - With/without covariates
   - Wrapper around `statsforecast.models.AutoARIMA`

3. ✅ **Timing metrics**
   - Peak timing error
   - Trough timing error
   - Directional accuracy
   - Arbitrage opportunity capture

4. ✅ **Experiment framework**
   - ExperimentConfig
   - ExperimentRunner with walk-forward backtest
   - ExperimentTracker

5. ✅ **Model comparison plots**
   - Multi-model comparison
   - Metric comparison bars

**Deliverable**: 3 statistical baselines with rigorous evaluation.

---

### Phase 3: ML Models (Week 5-6)
**Goal**: XGBoost with quantile regression

**Tasks**:
1. ✅ **Covariate selection**
   - Feature importance analysis
   - Start with top 10-15 features:
     - Lag prices (1h, 24h, 168h)
     - Solar/wind generation (most volatile)
     - Demand
     - Time features (hour, day of week)

2. ✅ **XGBoost model** (using Nixtla MLForecast)
   - Quantile regression (0.1, 0.5, 0.9)
   - Lag feature engineering
   - Wrapper around `mlforecast.MLForecast`

3. ✅ **Scenario generation**
   - Quantile-based scenarios
   - Monte Carlo sampling from quantiles

4. ✅ **Probabilistic metrics**
   - CRPS
   - Energy score
   - Calibration curves

5. ✅ **Diagnostic plots**
   - Residual analysis
   - Calibration curves
   - Feature importance

**Deliverable**: XGBoost model with probabilistic forecasts and scenario generation.

---

### Phase 4: Production-Ready Scenario Generation (Week 7-8)
**Goal**: Realistic scenarios with temporal correlations

**Tasks**:
1. 🟡 **Copula-based scenario generation** (MOVED UP from Phase 5!)
   - Implement `CopulaScenarioGenerator`
   - Fit correlation structure from historical forecast errors
   - Generate temporally-correlated scenarios
   - Compare with naive scenarios in optimization

2. ✅ **Optimizer integration**
   - Validate `ForecastResult` → `List[OptimizationInputTrajectory]` → optimizer pipeline
   - Test with copula scenarios vs quantile scenarios
   - Compare perfect forecast vs real forecasts in optimization
   - Measure impact of temporal correlation on profits

3. ✅ **Comprehensive backtesting**
   - Full 2023-2024 backtest
   - All models
   - All metrics (including simulated PnL!)
   - Statistical significance testing
   - Verify no time-travel artifacts

4. ✅ **Documentation**
   - API documentation
   - Usage examples
   - Experiment guide
   - **Document covariate forecasting approach**

5. ✅ **Performance optimization**
   - Profile bottlenecks
   - Parallelize where possible
   - Optimize data loading
   - Cache covariate forecasts

**Deliverable**: Production-ready forecasting framework with realistic scenarios, integrated with optimizer.

---

### Phase 5: Structural/Fundamental Models (Long-term)
**Goal**: Glass-box models based on market fundamentals

This phase implements a structural approach that models the actual market clearing mechanism by simulating the electricity supply stack (merit order).

**Architecture Overview**:
```
Fundamental Forecasts → Supply Stack Simulator → Price Distribution
        ↓                        ↓                         ↓
  (Demand, Wind,          (Merit Order             (Market Clearing
   Solar, etc.)            Dispatch)                  Price)
```

**Tasks**:

1. ✅ **Fundamental Variable Forecasters** (Reuse existing framework!)
   ```python
   class FundamentalForecaster:
       """
       Forecast the drivers of electricity prices.
       Uses existing IForecaster interface - just different target variables.
       """

       def __init__(self):
           # One forecaster per fundamental variable
           self.forecasters = {
               'demand': MLForecaster(covariates=['temp', 'hour', 'day_of_week']),
               'gen_solar': MLForecaster(covariates=['irradiance_forecast', 'hour']),
               'gen_wind_onshore': MLForecaster(covariates=['wind_speed_forecast']),
               'gen_wind_offshore': MLForecaster(covariates=['wind_speed_forecast']),
               # Thermal availability (outages)
               'available_nuclear': StatisticalForecaster(),
               'available_gas': StatisticalForecaster(),
           }

       def predict_all(self, horizon: int) -> Dict[str, ForecastResult]:
           """Generate probabilistic forecasts for all fundamental variables."""
           return {
               var: forecaster.predict(horizon)
               for var, forecaster in self.forecasters.items()
           }
   ```

2. ✅ **Supply Stack Simulator**
   ```python
   class SupplyStackModel:
       """
       Simulates electricity market clearing via merit order dispatch.

       This is a "glass-box" model - we can understand every component.
       """

       def __init__(self, plant_database: pl.DataFrame):
           """
           Args:
               plant_database: Static data on power plants
                   Columns: plant_id, technology, capacity_mw, marginal_cost_eur_mwh,
                           min_generation_mw, ramp_rate_mw_h
           """
           self.plants = plant_database.sort('marginal_cost_eur_mwh')

       def simulate_market_clearing(self,
                                    demand_mw: float,
                                    renewable_gen_mw: float,
                                    available_capacity: Dict[str, float]) -> float:
           """
           Simulate market clearing price for one hour.

           Logic:
           1. Calculate net load = demand - renewables
           2. Dispatch thermal plants in merit order (cheapest first)
           3. Price = marginal cost of last plant needed to meet demand

           Returns:
               Cleared market price (EUR/MWh)
           """
           net_load = demand_mw - renewable_gen_mw

           cumulative_capacity = 0
           clearing_price = 0

           for plant in self.plants.iter_rows(named=True):
               # Check if plant is available
               tech = plant['technology']
               if cumulative_capacity >= net_load:
                   break

               plant_capacity = min(
                   plant['capacity_mw'],
                   available_capacity.get(tech, plant['capacity_mw'])
               )

               cumulative_capacity += plant_capacity
               clearing_price = plant['marginal_cost_eur_mwh']

           # Scarcity pricing if demand > supply
           if cumulative_capacity < net_load:
               clearing_price = 3000  # Value of lost load (VOLL)

           return clearing_price

       def simulate_probabilistic(self,
                                  fundamental_forecasts: Dict[str, ForecastResult],
                                  n_samples: int = 1000) -> ForecastResult:
           """
           Generate probabilistic price forecast from fundamental forecasts.

           Args:
               fundamental_forecasts: Dict with ForecastResult for each driver
               n_samples: Number of Monte Carlo samples

           Returns:
               ForecastResult with price distribution
           """
           n_hours = len(fundamental_forecasts['demand'].forecast_df)
           price_samples = np.zeros((n_samples, n_hours))

           for i in range(n_samples):
               # Sample one trajectory for each fundamental
               demand_sample = fundamental_forecasts['demand'].get_samples(1)[0]
               solar_sample = fundamental_forecasts['gen_solar'].get_samples(1)[0]
               wind_sample = fundamental_forecasts['gen_wind_onshore'].get_samples(1)[0]

               # Simulate clearing price for each hour
               for h in range(n_hours):
                   renewable_gen = solar_sample[h] + wind_sample[h]
                   price_samples[i, h] = self.simulate_market_clearing(
                       demand_mw=demand_sample[h],
                       renewable_gen_mw=renewable_gen,
                       available_capacity={'nuclear': 8000, 'gas': 30000, ...}
                   )

           # Convert samples to ForecastResult with quantiles
           return self._samples_to_forecast_result(price_samples)
   ```

3. ✅ **Hybrid Approach** (Immediate value!)
   ```python
   class HybridStructuralModel(IForecaster):
       """
       Combines structural model with ML correction.

       Best of both worlds:
       - Structural model provides interpretable baseline
       - ML model learns to correct systematic biases
       """

       def __init__(self):
           self.fundamental_forecaster = FundamentalForecaster()
           self.supply_stack = SupplyStackModel(plant_database)
           self.ml_corrector = MLForecaster(covariates=[...])

       def predict(self, horizon: int) -> ForecastResult:
           # Step 1: Forecast fundamentals
           fundamental_forecasts = self.fundamental_forecaster.predict_all(horizon)

           # Step 2: Simulate price via supply stack
           structural_price = self.supply_stack.simulate_probabilistic(
               fundamental_forecasts
           )

           # Step 3: Use structural price as feature for ML model
           ml_features = self._prepare_features(
               structural_price=structural_price,
               fundamentals=fundamental_forecasts
           )

           # Step 4: ML learns to correct structural model biases
           corrected_price = self.ml_corrector.predict(
               horizon,
               future_covariates=ml_features
           )

           return corrected_price
   ```

4. ✅ **Plant Database Management**
   ```python
   # data/plant_database.py
   class PlantDatabase:
       """
       Manages static data on power plants.

       Data sources:
       - ENTSO-E transparency platform
       - National grid operators
       - Energy market reports
       """

       def load_plant_data(self, country: str = "DE") -> pl.DataFrame:
           """
           Load and process plant database.

           Returns DataFrame with:
           - plant_id, technology, capacity_mw
           - marginal_cost_eur_mwh (fuel cost + CO2 cost + O&M)
           - efficiency, ramp_rate_mw_h
           """
           ...

       def update_marginal_costs(self,
                                 gas_price: float,
                                 coal_price: float,
                                 co2_price: float):
           """
           Update marginal costs based on commodity prices.
           Critical for adapting to market regime changes.
           """
           ...
   ```

**Benefits of Structural Approach**:
- **Interpretability**: Can explain why price is high/low (e.g., "low wind + high demand")
- **Robustness**: Less sensitive to market regime changes (e.g., fuel price shocks)
- **Scenario analysis**: Can simulate counterfactuals ("what if nuclear shuts down?")
- **Regulatory compliance**: Easier to explain to regulators/auditors

**Implementation Path**:
1. **Phase 5a**: Build fundamental forecasters (reuse existing framework)
2. **Phase 5b**: Implement supply stack simulator (simple merit order)
3. **Phase 5c**: Hybrid model (structural + ML correction)
4. **Phase 5d**: Refine with plant database updates, fuel prices, CO2 costs

**Data Requirements**:
- Power plant database (ENTSO-E, national grids)
- Fuel prices (gas, coal)
- CO2 allowance prices (EUA)
- Weather forecasts (solar irradiance, wind speed)

---

### Phase 6: Advanced Features (Future)
**Goal**: State-of-the-art methods

**Tasks**:
1. ⏸️ **Bayesian VAR**
   - Multivariate modeling of price + generation + demand
   - Captures cross-variable dependencies

2. ⏸️ **Deep learning**
   - Temporal Fusion Transformer
   - N-BEATS

3. ⏸️ **Ensemble methods**
   - Model averaging across statistical/ML/structural
   - Stacking with meta-learner

4. ⏸️ **Online learning**
   - Incremental model updates
   - Adaptive to regime changes

5. ⏸️ **Causal inference**
   - Identify causal drivers (not just correlations)
   - Robust to policy interventions

---

## 5. Technical Decisions & Rationale

### 5.1 Why Nixtla Libraries?
- **StatsForecast**: Fast, optimized statistical models (100x faster than statsmodels)
- **MLForecast**: Seamless integration of sklearn/XGBoost with time series
- **Consistent API**: All models follow same interface
- **Active development**: Well-maintained, modern library
- **Already in dependencies**: statsforecast in pyproject.toml

### 5.2 Why Polars over Pandas?
- **Performance**: 5-10x faster for large datasets
- **Memory efficiency**: Lazy evaluation, optimized memory layout
- **Already in codebase**: ForecastOutput uses Polars
- **Future-proof**: Growing adoption, better for production

### 5.3 Why Quantile Scenarios First?
- **Simplicity**: Easy to implement and understand
- **Fast**: No expensive sampling
- **Interpretable**: Clear pessimistic/median/optimistic cases
- **Good enough**: Captures uncertainty for most use cases

### 5.4 Why Walk-Forward Backtesting?
- **Realistic**: Mimics production deployment (train on past, predict future)
- **Prevents leakage**: No future information in training
- **Robust**: Tests model stability over time
- **Standard practice**: Industry best practice for time series

### 5.5 Key Design Principles
1. **Model-agnostic**: Easy to add new models (Bayesian VAR, neural nets, etc.)
2. **Reproducible**: All experiments tracked with config + results
3. **Extensible**: Clean abstractions for metrics, plots, models
4. **Production-ready**: Performance-optimized, error handling, logging
5. **Pragmatic**: Start simple (Seasonal Naive), add complexity incrementally

---

## 6. Initial Experiments to Run

### Experiment 1: Baseline Comparison
**Goal**: Establish baseline performance

**Models**:
- Seasonal Naive (24h seasonality)
- MSTL (24h + 168h seasonality)
- SARIMA (auto-tuned with 24h + 168h)

**Settings**:
- Train: 2015-2022
- Test: 2023-2024
- Walk-forward: Daily re-training
- Evaluation: Critical 24h + Extended 36h windows

**Metrics**: WAPE, MAD, Bias, Peak Timing Error

### Experiment 2: Covariate Impact
**Goal**: Understand value of exogenous variables

**Models**:
- SARIMA without covariates
- SARIMA with demand only
- SARIMA with demand + solar + wind
- SARIMA with demand + solar + wind + lags

**Covariate selection**: Start with highly correlated features from feature_engineering.py

### Experiment 3: XGBoost Tuning
**Goal**: Optimize ML model

**Variables**:
- Number of lags: [1, 3, 7, 14]
- Tree depth: [3, 5, 7]
- Covariates: [top 5, top 10, top 20]
- Quantile levels: [0.1, 0.5, 0.9] vs [0.05, 0.25, 0.5, 0.75, 0.95]

### Experiment 4: Scenario Impact on Optimization
**Goal**: Measure value of probabilistic forecasts in optimization

**Setup**:
- Take a `ForecastResult` from XGBoost model
- Convert to `List[OptimizationInputTrajectory]` using different methods:
  - Perfect forecast (1 scenario)
  - Point forecast only (1 scenario)
  - 3 quantile scenarios (0.1, 0.5, 0.9)
  - 10 sampled scenarios
  - 100 sampled scenarios
- Run optimizer with each scenario set

**Compare**: Out-of-sample profit, battery utilization, risk metrics

---

## 7. Success Criteria

### Technical Criteria
- ✅ All models trainable in < 10 minutes on full dataset
- ✅ Forecast generation in < 1 second
- ✅ Evaluation pipeline in < 30 seconds
- ✅ 100% test coverage for core components
- ✅ Type hints and documentation for all public APIs

### Performance Criteria
- 📊 WAPE < 20% on 24h window (industry benchmark)
- 📊 Directional accuracy > 60% (better than coin flip)
- 📊 Peak timing error < 2 hours (catch peaks within ±2h)
- 📊 Beat seasonal naive baseline by >10% on all metrics
- 💰 **Simulated PnL > 70% of perfect forecast PnL** (key economic metric!)
- 💰 Positive profit in >80% of backtest days

### Integration Criteria
- ✅ Seamless `ForecastResult` → `List[OptimizationInputTrajectory]` → optimizer pipeline
- ✅ Multi-scenario optimization working with copula scenarios
- ✅ End-to-end backtest: data → forecast → optimize → evaluate
- 🔴 **No time-travel**: Backtest uses only information available at prediction time

---

## 8. Open Questions & Future Considerations

### Q1: How to source historical covariate forecasts?
- **Preferred**: Historical weather forecasts from services (DWD, ECMWF)
- **Fallback**: Build simple forecasters and validate against actual errors
- **Key insight**: Even imperfect covariate forecasts better than time-travel

### Q2: How to validate no time-travel?
- **Unit test**: Check that prediction date < min(covariate dates)
- **Sanity check**: If backtest performance too good → likely time-travel
- **Explicit logging**: Log covariate forecast vs actual RMSE

### Q3: How to handle missing data?
- **Short-term**: Forward fill or interpolate
- **Long-term**: Probabilistic imputation or model with missing data support

### Q4: How to detect distribution shifts?
- Monitor rolling WAPE
- Adversarial validation on recent data
- Retrain trigger based on performance degradation

### Q5: Should SimpleBatterySimulator match the real optimizer?
- **No** - it's intentionally simple for fast evaluation
- Purpose: Relative comparison ("is forecast A better than B?")
- Full optimizer evaluation happens separately (end-to-end test)

### Q6: How to handle renewable forecast uncertainty?
- Solar/wind forecasts have high uncertainty
- Use probabilistic forecasts for renewables as inputs?
- Ensemble approach with weather scenarios

### Q7: Should we forecast other variables jointly?
- Price + demand + renewables as multivariate problem
- Bayesian VAR or copula models
- Trade-off: complexity vs accuracy
- **Answer**: Yes, structural models do this naturally!

### Q8: How to optimize computational budget?
- Parallelize walk-forward backtest
- Use incremental learning (update models vs retrain)
- Cache intermediate results

---

## 9. Next Steps

1. **Review this strategy document** with team
2. **Prioritize features** based on business value
3. **Set up development environment**
   - Add missing dependencies (nixtla libraries)
   - Set up experiment tracking directory
4. **Begin Phase 1 implementation**
   - Start with enhanced ForecastOutput
   - Implement base classes
   - Create Seasonal Naive baseline
5. **Iterate based on feedback**

---

## 10. References & Resources

### Papers
- Hyndman & Athanasopoulos - Forecasting: Principles and Practice (Free online)
- Gneiting & Raftery - Strictly Proper Scoring Rules (CRPS)
- Nowotarski & Weron - Recent Advances in Electricity Price Forecasting (Survey)

### Libraries
- [Nixtla StatsForecast](https://nixtla.github.io/statsforecast/)
- [Nixtla MLForecast](https://nixtla.github.io/mlforecast/)
- [Polars](https://pola-rs.github.io/polars/)

### Related Work
- Feature engineering: [feature_engineering.py](../src/energy_trading/data/feature_engineering.py)
- Battery optimizer: [vectorized_optimizer.py](../src/energy_trading/optimization/vectorized_optimizer.py)
- Existing plots: [plot_utils.py](../src/energy_trading/plot/plot_utils.py)

---

**Document Status**: Draft v1.0
**Last Updated**: 2025-10-13
**Author**: Strategic Planning
**Next Review**: After Phase 1 completion
