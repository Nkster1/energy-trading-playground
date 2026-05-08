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


def quantile_calibration(actual: np.ndarray, predicted_quantile: np.ndarray) -> float:
    """
    Empirical quantile coverage.

    For a calibrated q-th quantile forecast, this should be close to q:
    mean(actual <= predicted_quantile).

    Args:
        actual: Actual values
        predicted_quantile: Predicted quantile values

    Returns:
        Empirical coverage probability
    """
    actual = np.asarray(actual, dtype=float)
    predicted_quantile = np.asarray(predicted_quantile, dtype=float)
    _validate_same_shape(actual, predicted_quantile, "actual", "predicted_quantile")
    return float(np.mean(actual <= predicted_quantile))


def quantile_calibration_error(actual: np.ndarray, predicted_quantile: np.ndarray, quantile: float) -> float:
    """
    Absolute calibration error for a quantile forecast.

    Args:
        actual: Actual values
        predicted_quantile: Predicted quantile values
        quantile: Nominal quantile level

    Returns:
        |empirical_coverage - quantile|
    """
    _validate_probability(quantile, "quantile")
    return abs(quantile_calibration(actual, predicted_quantile) - quantile)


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


def interval_coverage_error(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray, nominal_coverage: float) -> float:
    """
    Absolute calibration error for a prediction interval.

    Args:
        actual: Actual values
        lower: Lower bound of prediction interval
        upper: Upper bound of prediction interval
        nominal_coverage: Expected interval coverage, e.g. 0.90 for a 90% interval

    Returns:
        |empirical_coverage - nominal_coverage|
    """
    _validate_probability(nominal_coverage, "nominal_coverage")
    return abs(coverage_probability(actual, lower, upper) - nominal_coverage)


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


def crps_ensemble(actual: np.ndarray, samples: np.ndarray, sample_axis: int = 0) -> float:
    """
    Continuous Ranked Probability Score estimated from ensemble samples.

    For samples x_1..x_M and observation y:
    CRPS = mean(|x_m - y|) - 0.5 * mean(|x_m - x_j|)

    Args:
        actual: Actual values with shape (n_obs,)
        samples: Ensemble samples with shape (n_samples, n_obs) by default
        sample_axis: Axis containing the sample dimension

    Returns:
        Mean CRPS across observations. Lower is better.
    """
    actual = np.asarray(actual, dtype=float)
    samples = _samples_with_sample_axis_first(np.asarray(samples, dtype=float), sample_axis)
    _validate_samples(actual, samples)

    n_samples = samples.shape[0]
    term_observation = np.mean(np.abs(samples - actual), axis=0)

    sorted_samples = np.sort(samples, axis=0)
    coefficients = 2 * np.arange(1, n_samples + 1) - n_samples - 1
    pairwise_sum = 2 * np.sum(coefficients[:, None] * sorted_samples, axis=0)
    term_pairwise = 0.5 * pairwise_sum / (n_samples**2)

    return float(np.mean(term_observation - term_pairwise))


def interval_score(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float) -> float:
    """
    Mean interval score for a central (1-alpha) prediction interval.

    The score rewards narrow intervals but penalizes misses outside the interval.
    Lower is better.
    """
    _validate_probability(alpha, "alpha")
    actual = np.asarray(actual, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    _validate_same_shape(actual, lower, "actual", "lower")
    _validate_same_shape(actual, upper, "actual", "upper")

    score = (upper - lower).astype(float)
    score += (2 / alpha) * (lower - actual) * (actual < lower)
    score += (2 / alpha) * (actual - upper) * (actual > upper)
    return float(np.mean(score))


def weighted_interval_score(
    actual: np.ndarray,
    median: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    alphas: np.ndarray,
) -> float:
    """
    Weighted Interval Score for quantile forecasts represented as central intervals.

    Args:
        actual: Actual values with shape (n_obs,)
        median: Median forecast with shape (n_obs,)
        lower_bounds: Lower interval bounds with shape (n_intervals, n_obs)
        upper_bounds: Upper interval bounds with shape (n_intervals, n_obs)
        alphas: Miscoverage levels for each interval, shape (n_intervals,)

    Returns:
        Mean WIS across observations. Lower is better.
    """
    actual = np.asarray(actual, dtype=float)
    median = np.asarray(median, dtype=float)
    lower_bounds = np.asarray(lower_bounds, dtype=float)
    upper_bounds = np.asarray(upper_bounds, dtype=float)
    alphas = np.asarray(alphas, dtype=float)

    _validate_same_shape(actual, median, "actual", "median")
    if lower_bounds.shape != upper_bounds.shape:
        raise ValueError("lower_bounds and upper_bounds must have the same shape")
    if lower_bounds.ndim != 2:
        raise ValueError("lower_bounds and upper_bounds must have shape (n_intervals, n_obs)")
    if lower_bounds.shape[1] != actual.shape[0]:
        raise ValueError("interval bounds must have the same n_obs dimension as actual")
    if alphas.shape != (lower_bounds.shape[0],):
        raise ValueError("alphas must have shape (n_intervals,)")

    total = 0.5 * np.abs(actual - median)
    for lower, upper, alpha in zip(lower_bounds, upper_bounds, alphas, strict=True):
        _validate_probability(float(alpha), "alpha")
        interval_values = (upper - lower).astype(float)
        interval_values += (2 / alpha) * (lower - actual) * (actual < lower)
        interval_values += (2 / alpha) * (actual - upper) * (actual > upper)
        total += (alpha / 2) * interval_values

    return float(np.mean(total / (len(alphas) + 0.5)))


def energy_score(actual_paths: np.ndarray, sample_paths: np.ndarray, sample_axis: int = 0) -> float:
    """
    Energy score for multivariate scenario paths.

    Args:
        actual_paths: Actual paths with shape (n_obs, horizon)
        sample_paths: Sample paths with shape (n_samples, n_obs, horizon) by default
        sample_axis: Axis containing the sample dimension

    Returns:
        Mean energy score across observations. Lower is better.
    """
    actual_paths = np.asarray(actual_paths, dtype=float)
    sample_paths = _samples_with_sample_axis_first(np.asarray(sample_paths, dtype=float), sample_axis)

    if actual_paths.ndim != 2:
        raise ValueError("actual_paths must have shape (n_obs, horizon)")
    if sample_paths.ndim != 3:
        raise ValueError("sample_paths must have shape (n_samples, n_obs, horizon)")
    if sample_paths.shape[1:] != actual_paths.shape:
        raise ValueError("sample_paths dimensions after sample axis must match actual_paths")

    term_observation = np.mean(np.linalg.norm(sample_paths - actual_paths[None, :, :], axis=2), axis=0)
    pairwise_distances = np.linalg.norm(sample_paths[:, None, :, :] - sample_paths[None, :, :, :], axis=3)
    term_pairwise = 0.5 * np.mean(pairwise_distances, axis=(0, 1))
    return float(np.mean(term_observation - term_pairwise))


def pinball_loss_by_horizon(
    actual: np.ndarray,
    quantile_forecasts: np.ndarray,
    quantiles: np.ndarray,
) -> np.ndarray:
    """Pinball loss per quantile and per horizon.

    Args:
        actual: shape (n_obs, horizon) — realized values.
        quantile_forecasts: shape (n_quantiles, n_obs, horizon) — predicted quantiles.
        quantiles: shape (n_quantiles,) — quantile levels.

    Returns:
        Array of shape (n_quantiles, horizon) — mean pinball loss per quantile/horizon.
    """
    actual = np.asarray(actual, dtype=float)
    quantile_forecasts = np.asarray(quantile_forecasts, dtype=float)
    quantiles = np.asarray(quantiles, dtype=float)

    if actual.ndim != 2:
        raise ValueError("actual must have shape (n_obs, horizon)")
    if quantile_forecasts.ndim != 3:
        raise ValueError("quantile_forecasts must have shape (n_quantiles, n_obs, horizon)")
    if quantile_forecasts.shape[1:] != actual.shape:
        raise ValueError("quantile_forecasts[i] must match actual shape (n_obs, horizon)")
    if quantiles.shape != (quantile_forecasts.shape[0],):
        raise ValueError("quantiles must have shape (n_quantiles,)")

    result = np.empty((len(quantiles), actual.shape[1]), dtype=float)
    for k, tau in enumerate(quantiles):
        errors = actual - quantile_forecasts[k]
        result[k] = np.mean(np.where(errors >= 0, tau * errors, (tau - 1) * errors), axis=0)
    return result


def quantile_calibration_by_horizon(
    actual: np.ndarray,
    quantile_forecasts: np.ndarray,
    quantiles: np.ndarray,
) -> np.ndarray:
    """Empirical coverage per quantile and per horizon.

    Args:
        actual: shape (n_obs, horizon).
        quantile_forecasts: shape (n_quantiles, n_obs, horizon).
        quantiles: shape (n_quantiles,).

    Returns:
        Array of shape (n_quantiles, horizon) — empirical P(y <= q_hat).
    """
    actual = np.asarray(actual, dtype=float)
    quantile_forecasts = np.asarray(quantile_forecasts, dtype=float)
    quantiles = np.asarray(quantiles, dtype=float)

    if actual.ndim != 2:
        raise ValueError("actual must have shape (n_obs, horizon)")
    if quantile_forecasts.ndim != 3:
        raise ValueError("quantile_forecasts must have shape (n_quantiles, n_obs, horizon)")

    result = np.empty((len(quantiles), actual.shape[1]), dtype=float)
    for k in range(len(quantiles)):
        result[k] = np.mean(actual <= quantile_forecasts[k], axis=0)
    return result


def mean_pinball_loss(actual: np.ndarray, quantile_forecasts: np.ndarray, quantiles: np.ndarray) -> float:
    """Scalar mean pinball loss averaged across all quantiles and horizons."""
    return float(np.mean(pinball_loss_by_horizon(actual, quantile_forecasts, quantiles)))


def mean_calibration_error(actual: np.ndarray, quantile_forecasts: np.ndarray, quantiles: np.ndarray) -> float:
    """Scalar mean absolute calibration error averaged across quantiles and horizons."""
    coverage = quantile_calibration_by_horizon(actual, quantile_forecasts, quantiles)
    quantiles = np.asarray(quantiles, dtype=float)
    return float(np.mean(np.abs(coverage - quantiles[:, None])))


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


def _validate_same_shape(left: np.ndarray, right: np.ndarray, left_name: str, right_name: str) -> None:
    if left.shape != right.shape:
        raise ValueError(f"{left_name} and {right_name} must have the same shape")


def _validate_probability(value: float, name: str) -> None:
    if not 0 < value < 1:
        raise ValueError(f"{name} must be between 0 and 1")


def _samples_with_sample_axis_first(samples: np.ndarray, sample_axis: int) -> np.ndarray:
    if samples.ndim < 2:
        raise ValueError("samples must have at least two dimensions")
    return np.moveaxis(samples, sample_axis, 0)


def _validate_samples(actual: np.ndarray, samples: np.ndarray) -> None:
    if actual.ndim != 1:
        raise ValueError("actual must have shape (n_obs,)")
    if samples.ndim != 2:
        raise ValueError("samples must have shape (n_samples, n_obs)")
    if samples.shape[1] != actual.shape[0]:
        raise ValueError("samples must have the same n_obs dimension as actual")
