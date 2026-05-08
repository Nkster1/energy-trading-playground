"""Walk-forward forecast validator."""

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from energy_trading.forecast.models.base import IForecaster
from energy_trading.evaluation.metrics import compute_all_metrics


def create_train_val_split(
    data_df: pl.DataFrame,
    test_timestamps: list[datetime],
    forecast_horizon: int,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split data into train and validation sets, excluding all validation periods from train."""
    validation_mask = pl.lit(False)
    for test_ts in test_timestamps:
        period_mask = (pl.col("ds") >= test_ts) & (pl.col("ds") < test_ts + timedelta(hours=forecast_horizon))
        validation_mask = validation_mask | period_mask
    return data_df.filter(~validation_mask), data_df.filter(validation_mask)


@dataclass
class ForecastMetrics:
    test_timestamp: datetime
    horizon: int
    wape: float
    bias: float
    mae: float
    rmse: float
    mape: float
    pinball_loss_p50: float


@dataclass
class ValidationResults:
    metrics: list[ForecastMetrics]
    forecasts: pl.DataFrame
    actuals: pl.DataFrame
    test_timestamps: list[datetime]
    horizon: int

    def summary_stats(self) -> dict[str, float]:
        return {
            "mean_wape": np.mean([m.wape for m in self.metrics]),
            "std_wape": np.std([m.wape for m in self.metrics]),
            "mean_bias": np.mean([m.bias for m in self.metrics]),
            "std_bias": np.std([m.bias for m in self.metrics]),
            "mean_mae": np.mean([m.mae for m in self.metrics]),
            "mean_rmse": np.mean([m.rmse for m in self.metrics]),
            "mean_mape": np.mean([m.mape for m in self.metrics]),
            "mean_calibration": np.mean([m.pinball_loss_p50 for m in self.metrics]),
        }


class ForecastValidator:
    """Walk-forward forecast validator.

    Evaluates a forecaster across multiple test periods. Returns accuracy metrics only;
    PnL computation is the caller's responsibility.
    """

    def __init__(
        self,
        forecast_hour: int = 10,
        forecast_horizon: int = 38,
        n_test_periods: int = 10,
        test_frequency_days: int = 1,
        min_training_size: int = 168 * 4,
    ):
        self.forecast_hour = forecast_hour
        self.forecast_horizon = forecast_horizon
        self.n_test_periods = n_test_periods
        self.test_frequency_days = test_frequency_days
        self.min_training_size = min_training_size

    def _find_test_timestamps(self, data_df: pl.DataFrame) -> list[datetime]:
        all_timestamps = data_df["ds"].to_list()
        ts_to_idx = {ts: i for i, ts in enumerate(all_timestamps)}

        candidates = [
            ts for ts in all_timestamps
            if ts.hour == self.forecast_hour
            and self.min_training_size <= ts_to_idx[ts] < len(all_timestamps) - self.forecast_horizon
        ]

        test_timestamps: list[datetime] = []
        last_ts = None
        for ts in reversed(candidates):
            if last_ts is None or (last_ts - ts).total_seconds() / 86400 >= self.test_frequency_days:
                test_timestamps.append(ts)
                last_ts = ts
            if len(test_timestamps) >= self.n_test_periods:
                break

        if len(test_timestamps) < self.n_test_periods:
            print(f"Warning: only {len(test_timestamps)} valid test periods found, requested {self.n_test_periods}")

        return sorted(test_timestamps)

    def validate(
        self,
        forecaster: IForecaster,
        data_df: pl.DataFrame,
        quantity_name: str = "price",
        **predict_kwargs,
    ) -> ValidationResults:
        test_timestamps = self._find_test_timestamps(data_df)
        if not test_timestamps:
            raise ValueError("No valid test timestamps found")

        print(f"\nWalk-Forward Validation — {len(test_timestamps)} periods, horizon={self.forecast_horizon}h")

        metrics_list: list[ForecastMetrics] = []
        all_forecasts: list[pl.DataFrame] = []
        all_actuals: list[pl.DataFrame] = []

        for i, test_ts in enumerate(test_timestamps, 1):
            print(f"  [{i}/{len(test_timestamps)}] {test_ts}", end="")

            train_df = data_df.filter(pl.col("ds") < test_ts)
            test_df = data_df.filter(
                (pl.col("ds") >= test_ts) & (pl.col("ds") < test_ts + timedelta(hours=self.forecast_horizon))
            )

            if len(test_df) < self.forecast_horizon:
                print(" — skipped (insufficient future data)")
                continue

            forecaster.fit(train_df)
            result = forecaster.predict(horizon=self.forecast_horizon, **predict_kwargs)
            forecast_df = result.forecast_df

            actual = test_df[quantity_name].to_numpy()[: self.forecast_horizon]
            predicted = forecast_df[quantity_name].to_numpy()[: self.forecast_horizon]

            metrics_dict = compute_all_metrics(actual, predicted)
            metrics_list.append(ForecastMetrics(test_timestamp=test_ts, horizon=self.forecast_horizon, **metrics_dict))

            all_forecasts.append(forecast_df.with_columns([pl.lit(i).alias("fold"), pl.lit(test_ts).alias("test_timestamp")]))
            all_actuals.append(test_df.head(self.forecast_horizon).with_columns([pl.lit(i).alias("fold"), pl.lit(test_ts).alias("test_timestamp")]))

            print(f"  WAPE={metrics_dict['wape']:.1f}%  bias={metrics_dict['bias']:+.1f}")

        return ValidationResults(
            metrics=metrics_list,
            forecasts=pl.concat(all_forecasts),
            actuals=pl.concat(all_actuals),
            test_timestamps=test_timestamps,
            horizon=self.forecast_horizon,
        )

    def plot_diagnostics(self, results: ValidationResults, quantity_name: str = "price", figsize: tuple[int, int] = (16, 12)):
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, 2, figsize=figsize)
        fig.suptitle(f"Forecast Diagnostics — {len(results.metrics)} test periods", fontsize=14)

        test_dates = [m.test_timestamp for m in results.metrics]
        wapes = [m.wape for m in results.metrics]
        biases = [m.bias for m in results.metrics]

        forecast_vals = results.forecasts[quantity_name].to_numpy()
        actual_vals = results.actuals[quantity_name].to_numpy()
        residuals = forecast_vals - actual_vals

        ax = axes[0, 0]
        ax.plot(test_dates, wapes, marker="o")
        ax.axhline(np.mean(wapes), color="r", linestyle="--", label=f"mean={np.mean(wapes):.1f}%")
        ax.set_title("WAPE over time"); ax.set_ylabel("WAPE (%)"); ax.legend(); ax.grid(alpha=0.3)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

        ax = axes[0, 1]
        ax.plot(test_dates, biases, marker="o", color="orange")
        ax.axhline(0, color="black", alpha=0.3)
        ax.axhline(np.mean(biases), color="r", linestyle="--", label=f"mean={np.mean(biases):+.1f}")
        ax.set_title("Bias over time"); ax.set_ylabel("Bias (EUR/MWh)"); ax.legend(); ax.grid(alpha=0.3)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

        ax = axes[1, 0]
        ax.hist(residuals, bins=50, edgecolor="black", alpha=0.7)
        ax.axvline(0, color="r", linestyle="--")
        ax.set_title("Residuals distribution"); ax.set_xlabel("Forecast - Actual"); ax.grid(alpha=0.3)

        ax = axes[1, 1]
        ax.scatter(actual_vals, residuals, alpha=0.3, s=15)
        ax.axhline(0, color="r", linestyle="--")
        ax.set_title("Residuals vs actual"); ax.set_xlabel("Actual"); ax.set_ylabel("Residual"); ax.grid(alpha=0.3)

        horizons = list(range(1, results.horizon + 1))
        bias_by_horizon = [np.mean(residuals[h - 1:: results.horizon]) for h in horizons]
        ax = axes[2, 0]
        ax.plot(horizons, bias_by_horizon, marker="o", markersize=4)
        ax.axhline(0, color="r", linestyle="--", alpha=0.5)
        ax.set_title("Bias by horizon"); ax.set_xlabel("Horizon (h)"); ax.set_ylabel("Mean bias"); ax.grid(alpha=0.3)

        axes[2, 1].axis("off")

        plt.tight_layout()
        return fig

    def print_summary(self, results: ValidationResults) -> None:
        stats = results.summary_stats()
        print(f"\nValidation Summary ({len(results.metrics)} periods)")
        print(f"  WAPE : {stats['mean_wape']:.2f}% +/- {stats['std_wape']:.2f}%")
        print(f"  MAE  : {stats['mean_mae']:.2f}")
        print(f"  RMSE : {stats['mean_rmse']:.2f}")
        print(f"  Bias : {stats['mean_bias']:+.2f} +/- {stats['std_bias']:.2f}")
