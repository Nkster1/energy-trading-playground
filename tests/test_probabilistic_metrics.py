import numpy as np
import pytest

from energy_trading.evaluation.metrics import (
    crps_ensemble,
    energy_score,
    interval_coverage_error,
    interval_score,
    quantile_calibration,
    quantile_calibration_error,
    weighted_interval_score,
)


def test_quantile_calibration_and_error():
    actual = np.array([1.0, 2.0, 3.0, 4.0])
    predicted_q50 = np.array([1.5, 2.5, 2.5, 3.5])

    assert quantile_calibration(actual, predicted_q50) == 0.5
    assert quantile_calibration_error(actual, predicted_q50, 0.5) == 0.0


def test_interval_coverage_error():
    actual = np.array([1.0, 2.0, 3.0, 4.0])
    lower = np.array([0.0, 1.0, 4.0, 3.0])
    upper = np.array([2.0, 3.0, 5.0, 5.0])

    assert interval_coverage_error(actual, lower, upper, nominal_coverage=0.75) == 0.0


def test_crps_ensemble_matches_known_two_sample_case():
    actual = np.array([2.0])
    samples = np.array([[1.0], [3.0]])

    assert crps_ensemble(actual, samples) == pytest.approx(0.5)


def test_interval_score_inside_interval_is_width():
    actual = np.array([2.0])
    lower = np.array([1.0])
    upper = np.array([3.0])

    assert interval_score(actual, lower, upper, alpha=0.2) == pytest.approx(2.0)


def test_weighted_interval_score_for_one_inside_interval():
    actual = np.array([2.0])
    median = np.array([2.0])
    lower_bounds = np.array([[1.0]])
    upper_bounds = np.array([[3.0]])
    alphas = np.array([0.2])

    assert weighted_interval_score(actual, median, lower_bounds, upper_bounds, alphas) == pytest.approx(0.2 / 1.5)


def test_energy_score_deterministic_sample_is_l2_distance():
    actual_paths = np.array([[1.0, 2.0]])
    sample_paths = np.array([[[2.0, 2.0]]])

    assert energy_score(actual_paths, sample_paths) == pytest.approx(1.0)
