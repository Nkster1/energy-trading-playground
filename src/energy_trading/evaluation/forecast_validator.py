"""
Robust forecast validation framework with walk-forward testing.

This module provides comprehensive evaluation of forecasting models across
multiple test periods with proper temporal validation.

Key Features:
- Walk-forward validation (multiple test folds)
- WAPE, bias, calibration, and other metrics
- Diagnostic plots (residuals, calibration, bias by horizon)
- Test at consistent times (e.g., daily at 10:00 AM)
- Configurable forecast horizons
"""

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import matplotlib.pyplot as plt

from energy_trading.forecast.models.base import IForecaster
from energy_trading.evaluation.metrics import compute_all_metrics
from energy_trading.evaluation.simple_battery_simulator import simulated_trading_pnl


def create_train_val_split(
    data_df: pl.DataFrame,
    test_timestamps: list[datetime],
    forecast_horizon: int,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Split data into training and validation sets.

    Excludes all validation periods from the training set to prevent data leakage.

    Args:
        data_df: Full dataset with 'ds' column
        test_timestamps: List of validation test timestamps
        forecast_horizon: Forecast horizon in hours

    Returns:
        Tuple of (train_df, val_df)
            - train_df: Data with validation periods removed
            - val_df: Only the validation periods
    """
    # Create a mask for validation periods
    validation_mask = pl.lit(False)

    for test_ts in test_timestamps:
        # Each validation period spans [test_ts, test_ts + forecast_horizon)
        period_mask = (pl.col("ds") >= test_ts) & (pl.col("ds") < test_ts + timedelta(hours=forecast_horizon))
        validation_mask = validation_mask | period_mask

    # Split the data
    val_df = data_df.filter(validation_mask)
    train_df = data_df.filter(~validation_mask)

    return train_df, val_df


@dataclass
class ForecastMetrics:
    """Metrics for a single forecast fold."""

    test_timestamp: datetime
    horizon: int
    wape: float  # Weighted Absolute Percentage Error
    bias: float  # Mean forecast error (positive = overforecast)
    mae: float  # Mean Absolute Error
    rmse: float  # Root Mean Squared Error
    mape: float  # Mean Absolute Percentage Error
    pinball_loss_p50: float  # Calibration metric (lower = better)
    trading_pnl: float  # PnL from simulated battery trading (EUR)
    perfect_foresight_pnl: float  # Maximum possible PnL with perfect forecast (EUR)
    pnl_capture_ratio: float  # Fraction of perfect PnL captured (0-1)


@dataclass
class ValidationResults:
    """Results from walk-forward validation."""

    metrics: list[ForecastMetrics]
    forecasts: pl.DataFrame  # All forecasts concatenated
    actuals: pl.DataFrame  # All actual values
    test_timestamps: list[datetime]
    horizon: int

    def summary_stats(self) -> dict[str, float]:
        """Compute aggregate statistics across all folds."""
        return {
            "mean_wape": np.mean([m.wape for m in self.metrics]),
            "std_wape": np.std([m.wape for m in self.metrics]),
            "mean_bias": np.mean([m.bias for m in self.metrics]),
            "std_bias": np.std([m.bias for m in self.metrics]),
            "mean_mae": np.mean([m.mae for m in self.metrics]),
            "mean_rmse": np.mean([m.rmse for m in self.metrics]),
            "mean_mape": np.mean([m.mape for m in self.metrics]),
            "mean_calibration": np.mean([m.pinball_loss_p50 for m in self.metrics]),
            "total_trading_pnl": np.sum([m.trading_pnl for m in self.metrics]),
            "mean_trading_pnl": np.mean([m.trading_pnl for m in self.metrics]),
            "total_perfect_pnl": np.sum([m.perfect_foresight_pnl for m in self.metrics]),
            "mean_pnl_capture_ratio": np.mean([m.pnl_capture_ratio for m in self.metrics]),
        }


class ForecastValidator:
    """
    Walk-forward forecast validator with comprehensive diagnostics.

    Evaluates forecasting models using multiple test periods to ensure
    robust performance assessment.

    Example:
        >>> validator = ForecastValidator(
        ...     forecast_hour=10,  # Test at 10:00 AM daily
        ...     forecast_horizon=38,  # Forecast 38 hours ahead
        ...     n_test_periods=10,  # 10 test folds
        ...     test_frequency_days=1  # One day apart
        ... )
        >>>
        >>> # Run validation
        >>> results = validator.validate(forecaster, data_df)
        >>>
        >>> # Get summary
        >>> validator.print_summary(results)
        >>>
        >>> # Generate diagnostic plots
        >>> fig = validator.plot_diagnostics(results)
        >>> plt.show()

    Args:
        forecast_hour: Hour of day to generate forecasts (0-23)
        forecast_horizon: Number of hours to forecast ahead
        n_test_periods: Number of test folds to evaluate
        test_frequency_days: Days between consecutive test periods
        min_training_size: Minimum training samples required
    """

    def __init__(
        self,
        forecast_hour: int = 10,
        forecast_horizon: int = 38,
        n_test_periods: int = 10,
        test_frequency_days: int = 1,
        min_training_size: int = 168 * 4,  # 4 weeks minimum
        battery_capacity_mwh: float = 2.0,
        battery_power_mw: float = 1.0,
    ):
        self.forecast_hour = forecast_hour
        self.forecast_horizon = forecast_horizon
        self.n_test_periods = n_test_periods
        self.test_frequency_days = test_frequency_days
        self.min_training_size = min_training_size
        self.battery_capacity_mwh = battery_capacity_mwh
        self.battery_power_mw = battery_power_mw

    def _find_test_timestamps(self, data_df: pl.DataFrame) -> list[datetime]:
        """
        Find valid test timestamps in the data.

        Test timestamps are:
        - At the specified forecast_hour
        - Spaced by test_frequency_days
        - Have enough future data for the forecast horizon
        - Have enough past data for training

        Args:
            data_df: Full dataset with 'ds' column

        Returns:
            List of test timestamps
        """
        all_timestamps = data_df["ds"].to_list()

        # Filter to timestamps at forecast hour
        candidates = [ts for ts in all_timestamps if ts.hour == self.forecast_hour]

        # Need enough training data before and forecast horizon after
        min_idx = self.min_training_size
        max_idx = len(all_timestamps) - self.forecast_horizon

        valid_candidates = []
        for ts in candidates:
            try:
                idx = all_timestamps.index(ts)
                if min_idx <= idx < max_idx:
                    valid_candidates.append(ts)
            except ValueError:
                continue

        # Select n_test_periods spaced by test_frequency_days
        if len(valid_candidates) < self.n_test_periods:
            print(f"⚠️  Warning: Only {len(valid_candidates)} valid test periods found, requested {self.n_test_periods}")

        # Space them out by test_frequency_days, starting from the END (most recent)
        test_timestamps = []
        last_ts = None

        # Iterate backwards from the most recent date
        for ts in reversed(valid_candidates):
            if last_ts is None:
                test_timestamps.append(ts)
                last_ts = ts
            else:
                days_diff = (last_ts - ts).total_seconds() / (24 * 3600)
                if days_diff >= self.test_frequency_days:
                    test_timestamps.append(ts)
                    last_ts = ts

            if len(test_timestamps) >= self.n_test_periods:
                break

        # Return in chronological order (oldest to newest)
        return sorted(test_timestamps)

    def validate(
        self,
        forecaster: IForecaster,
        data_df: pl.DataFrame,
        quantity_name: str = "price",
        **predict_kwargs,
    ) -> ValidationResults:
        """
        Run walk-forward validation on the forecaster.

        For each test period:
        1. Train on all data up to test timestamp
        2. Forecast for the next forecast_horizon hours
        3. Compare with actual values
        4. Compute metrics

        Args:
            forecaster: Forecasting model implementing IForecaster
            data_df: Full dataset with 'ds' and target column
            quantity_name: Name of target variable
            **predict_kwargs: Additional kwargs for forecaster.predict()

        Returns:
            ValidationResults with metrics and forecasts
        """
        test_timestamps = self._find_test_timestamps(data_df)

        if len(test_timestamps) == 0:
            msg = "No valid test timestamps found!"
            raise ValueError(msg)

        print(f"\n{'=' * 60}")
        print("Walk-Forward Validation")
        print(f"{'=' * 60}")
        print(f"Test periods: {len(test_timestamps)}")
        print(f"Forecast hour: {self.forecast_hour}:00")
        print(f"Forecast horizon: {self.forecast_horizon} hours")
        print(f"First test: {test_timestamps[0]}")
        print(f"Last test: {test_timestamps[-1]}")
        print(f"{'=' * 60}\n")

        metrics_list = []
        all_forecasts = []
        all_actuals = []

        for i, test_ts in enumerate(test_timestamps, 1):
            print(f"[{i}/{len(test_timestamps)}] Testing at {test_ts}...")

            # Split data
            train_df = data_df.filter(pl.col("ds") < test_ts)
            test_df = data_df.filter(
                (pl.col("ds") >= test_ts) & (pl.col("ds") < test_ts + timedelta(hours=self.forecast_horizon))
            )

            if len(test_df) < self.forecast_horizon:
                print("  ⚠️  Skipping - insufficient future data")
                continue

            # Train model
            forecaster.fit(train_df)

            # Predict
            result = forecaster.predict(horizon=self.forecast_horizon, **predict_kwargs)

            # Extract predictions
            if hasattr(result, "forecast_df"):
                forecast_df = result.forecast_df
            else:
                forecast_df = result

            # Get actual and predicted values
            actual = test_df[quantity_name].to_numpy()[: self.forecast_horizon]
            predicted = forecast_df[quantity_name].to_numpy()[: self.forecast_horizon]

            # Compute all metrics
            metrics_dict = compute_all_metrics(actual, predicted)

            # Compute PnL metrics
            trading_pnl = simulated_trading_pnl(
                y_true=actual,
                y_pred=predicted,
                battery_capacity_mwh=self.battery_capacity_mwh,
                battery_power_mw=self.battery_power_mw,
            )

            # Perfect foresight PnL (using actual prices as both forecast and actual)
            perfect_pnl = simulated_trading_pnl(
                y_true=actual,
                y_pred=actual,  # Perfect forecast
                battery_capacity_mwh=self.battery_capacity_mwh,
                battery_power_mw=self.battery_power_mw,
            )

            # PnL capture ratio
            pnl_capture = trading_pnl / perfect_pnl if perfect_pnl > 0 else 0.0

            # Create ForecastMetrics object
            metrics = ForecastMetrics(
                test_timestamp=test_ts,
                horizon=self.forecast_horizon,
                **metrics_dict,
                trading_pnl=trading_pnl,
                perfect_foresight_pnl=perfect_pnl,
                pnl_capture_ratio=pnl_capture,
            )
            metrics_list.append(metrics)

            # Store forecasts and actuals
            forecast_df_with_fold = forecast_df.with_columns([
                pl.lit(i).alias("fold"),
                pl.lit(test_ts).alias("test_timestamp"),
            ])
            all_forecasts.append(forecast_df_with_fold)

            test_df_with_fold = test_df.head(self.forecast_horizon).with_columns([
                pl.lit(i).alias("fold"),
                pl.lit(test_ts).alias("test_timestamp"),
            ])
            all_actuals.append(test_df_with_fold)

            print(
                f"  WAPE: {metrics.wape:.2f}%, Bias: {metrics.bias:+.2f}, Calibration: {metrics.pinball_loss_p50:.2f}"
            )

        # Combine results
        forecasts_df = pl.concat(all_forecasts)
        actuals_df = pl.concat(all_actuals)

        print(f"\n{'=' * 60}")
        print("✅ Validation Complete")
        print(f"{'=' * 60}\n")

        return ValidationResults(
            metrics=metrics_list,
            forecasts=forecasts_df,
            actuals=actuals_df,
            test_timestamps=test_timestamps,
            horizon=self.forecast_horizon,
        )

    def plot_diagnostics(
        self,
        results: ValidationResults,
        quantity_name: str = "price",
        figsize: tuple[int, int] = (16, 12),
    ) -> plt.Figure:
        """
        Generate comprehensive diagnostic plots.

        Creates 8 subplots:
        1. WAPE over test periods
        2. Bias over test periods
        3. Residuals histogram (all folds)
        4. Residuals vs actual (all folds)
        5. Bias by forecast horizon
        6. Calibration over time
        7. Trading PnL over time
        8. PnL Capture Ratio over time

        Args:
            results: ValidationResults from validate()
            quantity_name: Name of target variable
            figsize: Figure size

        Returns:
            matplotlib Figure
        """
        fig, axes = plt.subplots(4, 2, figsize=(figsize[0], figsize[1] + 4))
        fig.suptitle(
            f"Forecast Diagnostics - {len(results.metrics)} Test Periods",
            fontsize=16,
            fontweight="bold",
        )

        # Extract data
        test_dates = [m.test_timestamp for m in results.metrics]
        wapes = [m.wape for m in results.metrics]
        biases = [m.bias for m in results.metrics]
        calibrations = [m.pinball_loss_p50 for m in results.metrics]
        trading_pnls = [m.trading_pnl for m in results.metrics]
        pnl_capture_ratios = [m.pnl_capture_ratio for m in results.metrics]

        # Combine forecasts and actuals
        forecast_vals = results.forecasts[quantity_name].to_numpy()
        actual_vals = results.actuals[quantity_name].to_numpy()
        residuals = forecast_vals - actual_vals

        # 1. WAPE over time
        ax = axes[0, 0]
        ax.plot(test_dates, wapes, marker="o", linewidth=2, markersize=8)
        ax.axhline(
            np.mean(wapes),
            color="r",
            linestyle="--",
            label=f"Mean: {np.mean(wapes):.2f}%",
        )
        ax.set_xlabel("Test Date")
        ax.set_ylabel("WAPE (%)")
        ax.set_title("Weighted Absolute Percentage Error Over Time")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

        # 2. Bias over time
        ax = axes[0, 1]
        ax.plot(test_dates, biases, marker="o", linewidth=2, markersize=8, color="orange")
        ax.axhline(0, color="black", linestyle="-", alpha=0.3)
        ax.axhline(
            np.mean(biases),
            color="r",
            linestyle="--",
            label=f"Mean: {np.mean(biases):+.2f}",
        )
        ax.set_xlabel("Test Date")
        ax.set_ylabel("Bias (€/MWh)")
        ax.set_title("Forecast Bias Over Time (+ = Overforecast)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

        # 3. Residuals histogram
        ax = axes[1, 0]
        ax.hist(residuals, bins=50, edgecolor="black", alpha=0.7)
        ax.axvline(0, color="r", linestyle="--", linewidth=2)
        ax.axvline(
            np.mean(residuals),
            color="orange",
            linestyle="--",
            linewidth=2,
            label=f"Mean: {np.mean(residuals):+.2f}",
        )
        ax.set_xlabel("Residual (Forecast - Actual)")
        ax.set_ylabel("Frequency")
        ax.set_title(f"Residuals Distribution (All {len(results.metrics)} Folds)")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 4. Residuals vs actual (scatter)
        ax = axes[1, 1]
        ax.scatter(actual_vals, residuals, alpha=0.3, s=20)
        ax.axhline(0, color="r", linestyle="--", linewidth=2)
        ax.set_xlabel(f"Actual {quantity_name}")
        ax.set_ylabel("Residual (Forecast - Actual)")
        ax.set_title("Residuals vs Actual Values")
        ax.grid(True, alpha=0.3)

        # 5. Bias by forecast horizon
        ax = axes[2, 0]
        horizons = list(range(1, results.horizon + 1))
        bias_by_horizon = []
        for h in horizons:
            mask = (np.arange(len(residuals)) % results.horizon) == (h - 1)
            horizon_residuals = residuals[mask]
            bias_by_horizon.append(np.mean(horizon_residuals))

        ax.plot(horizons, bias_by_horizon, linewidth=2, marker="o", markersize=4)
        ax.axhline(0, color="r", linestyle="--", alpha=0.5)
        ax.set_xlabel("Forecast Horizon (hours)")
        ax.set_ylabel("Mean Bias (€/MWh)")
        ax.set_title("Bias by Forecast Horizon")
        ax.grid(True, alpha=0.3)

        # 6. Calibration over time
        ax = axes[2, 1]
        ax.plot(
            test_dates,
            calibrations,
            linewidth=2,
            marker="o",
            markersize=8,
            color="purple",
        )
        ax.axhline(
            np.mean(calibrations),
            color="r",
            linestyle="--",
            label=f"Mean: {np.mean(calibrations):.2f}",
        )
        ax.set_xlabel("Test Date")
        ax.set_ylabel("Pinball Loss (p=0.5)")
        ax.set_title("Calibration Over Time (Lower = Better)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

        # 7. Trading PnL over time
        ax = axes[3, 0]
        ax.plot(test_dates, trading_pnls, linewidth=2, marker="o", markersize=8, color="green", label="Trading PnL")
        ax.axhline(0, color="black", linestyle="-", alpha=0.3)
        ax.axhline(
            np.mean(trading_pnls),
            color="r",
            linestyle="--",
            label=f"Mean: {np.mean(trading_pnls):.2f} EUR",
        )
        ax.set_xlabel("Test Date")
        ax.set_ylabel("PnL (EUR)")
        ax.set_title("Trading PnL Over Time (Battery Simulation)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

        # 8. PnL Capture Ratio over time
        ax = axes[3, 1]
        ax.plot(
            test_dates,
            pnl_capture_ratios,
            linewidth=2,
            marker="o",
            markersize=8,
            color="darkgreen",
        )
        ax.axhline(
            np.mean(pnl_capture_ratios),
            color="r",
            linestyle="--",
            label=f"Mean: {np.mean(pnl_capture_ratios):.2%}",
        )
        ax.axhline(0.5, color="orange", linestyle=":", alpha=0.5, label="50% threshold")
        ax.set_xlabel("Test Date")
        ax.set_ylabel("PnL Capture Ratio")
        ax.set_title("PnL Capture Ratio Over Time (Forecast PnL / Perfect PnL)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=0)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

        plt.tight_layout()
        return fig

    def print_summary(self, results: ValidationResults) -> None:
        """
        Print summary statistics from validation.

        Args:
            results: ValidationResults from validate()
        """
        stats = results.summary_stats()

        print(f"\n{'=' * 60}")
        print(f"VALIDATION SUMMARY ({len(results.metrics)} test periods)")
        print(f"{'=' * 60}")
        print("\nAccuracy Metrics:")
        print(f"  WAPE:  {stats['mean_wape']:.2f}% ± {stats['std_wape']:.2f}%")
        print(f"  MAE:   {stats['mean_mae']:.2f}")
        print(f"  RMSE:  {stats['mean_rmse']:.2f}")
        print(f"  MAPE:  {stats['mean_mape']:.2f}%")
        print("\nBias Analysis:")
        print(f"  Mean Bias: {stats['mean_bias']:+.2f} ± {stats['std_bias']:.2f}")
        if abs(stats["mean_bias"]) < 1.0:
            print("  ✓ Low bias (well-calibrated)")
        elif stats["mean_bias"] > 0:
            print("  ⚠️  Positive bias (tends to overforecast)")
        else:
            print("  ⚠️  Negative bias (tends to underforecast)")
        print("\nCalibration:")
        print(f"  Pinball Loss (p=0.5): {stats['mean_calibration']:.2f}")
        print("  (Lower is better - perfect calibration = 0)")
        print("\nTrading Performance (Battery Simulation):")
        print(f"  Total Trading PnL: {stats['total_trading_pnl']:.2f} EUR")
        print(f"  Mean PnL per period: {stats['mean_trading_pnl']:.2f} EUR")
        print(f"  Total Perfect PnL: {stats['total_perfect_pnl']:.2f} EUR")
        print(f"  PnL Capture Ratio: {stats['mean_pnl_capture_ratio']:.2%}")
        if stats["mean_pnl_capture_ratio"] > 0.5:
            print("  ✓ Strong forecast quality (>50% of perfect PnL captured)")
        elif stats["mean_pnl_capture_ratio"] > 0.2:
            print("  ⚠️  Moderate forecast quality (20-50% of perfect PnL)")
        else:
            print("  ❌ Poor forecast quality (<20% of perfect PnL)")
        print(f"{'=' * 60}\n")
