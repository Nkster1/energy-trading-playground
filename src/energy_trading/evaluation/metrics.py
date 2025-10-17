"""
Reusable forecast evaluation metrics.

This module provides standardized metric calculations for forecast evaluation.
All metrics operate on numpy arrays of actual and predicted values.
"""

import numpy as np


def wape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """
    Weighted Absolute Percentage Error.

    WAPE = sum(|actual - predicted|) / sum(|actual|) * 100

    This is preferred over MAPE as it doesn't explode with small actual values.

    Args:
        actual: Actual values
        predicted: Predicted values

    Returns:
        WAPE as percentage
    """
    return float(np.sum(np.abs(predicted - actual)) / (np.sum(np.abs(actual)) + 1e-10) * 100)


def bias(actual: np.ndarray, predicted: np.ndarray) -> float:
    """
    Mean forecast bias (mean error).

    Bias = mean(predicted - actual)

    Positive bias = overforecasting
    Negative bias = underforecasting

    Args:
        actual: Actual values
        predicted: Predicted values

    Returns:
        Mean bias
    """
    return float(np.mean(predicted - actual))


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """
    Mean Absolute Error.

    MAE = mean(|actual - predicted|)

    Args:
        actual: Actual values
        predicted: Predicted values

    Returns:
        Mean absolute error
    """
    return float(np.mean(np.abs(predicted - actual)))


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """
    Root Mean Squared Error.

    RMSE = sqrt(mean((actual - predicted)^2))

    Args:
        actual: Actual values
        predicted: Predicted values

    Returns:
        Root mean squared error
    """
    return float(np.sqrt(np.mean((predicted - actual) ** 2)))


def mape(actual: np.ndarray, predicted: np.ndarray, epsilon: float = 1e-10) -> float:
    """
    Mean Absolute Percentage Error.

    MAPE = mean(|actual - predicted| / |actual|) * 100

    Note: Can be unstable with small actual values. Consider using WAPE instead.

    Args:
        actual: Actual values
        predicted: Predicted values
        epsilon: Small constant to avoid division by zero

    Returns:
        MAPE as percentage
    """
    return float(np.mean(np.abs((predicted - actual) / (np.abs(actual) + epsilon))) * 100)


def pinball_loss(actual: np.ndarray, predicted: np.ndarray, quantile: float = 0.5) -> float:
    """
    Pinball loss for quantile forecasts.

    For point forecasts (quantile=0.5), this measures calibration.
    A value close to 0 indicates well-calibrated forecasts.

    Loss = mean(max(quantile * (actual - predicted), (quantile - 1) * (actual - predicted)))

    Args:
        actual: Actual values
        predicted: Predicted values (or quantile forecast)
        quantile: Quantile level (0.5 for median/point forecast)

    Returns:
        Pinball loss
    """
    errors = actual - predicted
    return float(np.mean(np.where(errors >= 0, quantile * errors, (quantile - 1) * errors)))


def coverage_probability(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """
    Empirical coverage probability of prediction intervals.

    Calculates the proportion of actual values that fall within
    the prediction interval [lower, upper].

    For a 90% prediction interval, coverage should be close to 0.90.

    Args:
        actual: Actual values
        lower: Lower bound of prediction interval
        upper: Upper bound of prediction interval

    Returns:
        Coverage probability (0 to 1)
    """
    within_interval = (actual >= lower) & (actual <= upper)
    return float(np.mean(within_interval))


def interval_width(lower: np.ndarray, upper: np.ndarray) -> float:
    """
    Mean width of prediction intervals.

    Narrower intervals are better (given adequate coverage).

    Args:
        lower: Lower bound of prediction interval
        upper: Upper bound of prediction interval

    Returns:
        Mean interval width
    """
    return float(np.mean(upper - lower))


def skill_score(actual: np.ndarray, predicted: np.ndarray, baseline_predicted: np.ndarray) -> float:
    """
    Forecast skill score relative to a baseline model.

    SS = 1 - (MSE_model / MSE_baseline)

    A value > 0 means the model is better than baseline.
    A value < 0 means the model is worse than baseline.

    Args:
        actual: Actual values
        predicted: Model predictions
        baseline_predicted: Baseline model predictions (e.g., naive forecast)

    Returns:
        Skill score
    """
    mse_model = np.mean((predicted - actual) ** 2)
    mse_baseline = np.mean((baseline_predicted - actual) ** 2)
    return float(1 - (mse_model / (mse_baseline + 1e-10)))


def compute_all_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """
    Compute all standard forecast metrics at once.

    Args:
        actual: Actual values
        predicted: Predicted values

    Returns:
        Dictionary with all metrics
    """
    return {
        "wape": wape(actual, predicted),
        "bias": bias(actual, predicted),
        "mae": mae(actual, predicted),
        "rmse": rmse(actual, predicted),
        "mape": mape(actual, predicted),
        "pinball_loss_p50": pinball_loss(actual, predicted, quantile=0.5),
    }
