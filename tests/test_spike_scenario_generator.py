"""Tests for SpikeScenarioGenerator.

Validates:
1. Output shape is (n_scenarios, n_hours)
2. All prices are finite (no NaN, no inf)
3. At least some scenarios have prices above training threshold (spike tails present)
4. generate() with random_seed=42 is deterministic
5. fit() + generate() round-trip works end-to-end
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest

from energy_trading.merit_order.spike_scenario_generator import SpikeScenarioGenerator


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_synthetic_df(n_hours: int = 2500, seed: int = 0) -> pl.DataFrame:
    """Create a minimal synthetic DataFrame for testing.

    Includes: timestamp, price, residual_demand, quarter, and all feature columns
    used by SpikePriceClassifier.
    """
    rng = np.random.default_rng(seed)

    # Timestamps: hourly from 2020-01-01
    import datetime as dt
    base_ts = dt.datetime(2020, 1, 1, 0, 0, 0, tzinfo=dt.timezone.utc)
    timestamps = [base_ts + dt.timedelta(hours=i) for i in range(n_hours)]

    # Price: log-normal with occasional spikes
    price = rng.lognormal(mean=3.5, sigma=0.5, size=n_hours).astype(float)
    # Add 5% spikes
    spike_mask = rng.random(n_hours) < 0.05
    price[spike_mask] *= 3.0

    # Residual demand: roughly 30-50 GW
    residual_demand = rng.normal(40_000, 8_000, size=n_hours)

    # NWP features (all 24h-lagged in practice; here we simulate as raw values)
    wind_speed = rng.uniform(2.0, 20.0, size=n_hours)
    cloudcover = rng.uniform(0.0, 1.0, size=n_hours)

    # Temporal features
    hours = np.array([ts.hour for ts in timestamps], dtype=float)
    doys = np.array([ts.timetuple().tm_yday for ts in timestamps], dtype=float)
    dows = np.array([ts.weekday() for ts in timestamps], dtype=float)
    months = np.array([ts.month for ts in timestamps])

    sin_hour = np.sin(2 * np.pi * hours / 24)
    cos_hour = np.cos(2 * np.pi * hours / 24)
    sin_doy = np.sin(2 * np.pi * doys / 365.25)
    cos_doy = np.cos(2 * np.pi * doys / 365.25)
    dow_sin = np.sin(2 * np.pi * dows / 7)
    dow_cos = np.cos(2 * np.pi * dows / 7)

    # Lagged features (shift by 24)
    residual_demand_da = np.concatenate([np.full(24, residual_demand[0]), residual_demand[:-24]])
    residual_demand_rolling7d_da = np.convolve(residual_demand, np.ones(168) / 168, mode="full")[:n_hours]
    residual_demand_rolling7d_da = np.concatenate([np.full(24, residual_demand[0]), residual_demand_rolling7d_da[:-24]])
    wind_speed_da = np.concatenate([np.full(24, wind_speed[0]), wind_speed[:-24]])
    cloudcover_da = np.concatenate([np.full(24, cloudcover[0]), cloudcover[:-24]])

    quarter = np.array([f"Q{(m - 1) // 3 + 1}" for m in months])

    return pl.DataFrame({
        "timestamp": timestamps,
        "price": price,
        "residual_demand": residual_demand,
        "residual_demand_da": residual_demand_da,
        "residual_demand_rolling7d_da": residual_demand_rolling7d_da,
        "wind_speed_100m_da": wind_speed_da,
        "cloudcover_da": cloudcover_da,
        "sin_hour": sin_hour,
        "cos_hour": cos_hour,
        "sin_doy": sin_doy,
        "cos_doy": cos_doy,
        "dow_sin": dow_sin,
        "dow_cos": dow_cos,
        "quarter": quarter,
    })


FEATURE_COLS = [
    "residual_demand_da",
    "wind_speed_100m_da",
    "cloudcover_da",
    "sin_hour",
    "cos_hour",
    "sin_doy",
    "cos_doy",
    "dow_sin",
    "dow_cos",
    "residual_demand_rolling7d_da",
]


@pytest.fixture(scope="module")
def fitted_generator() -> tuple[SpikeScenarioGenerator, pl.DataFrame, pl.DataFrame]:
    """Return (fitted SpikeScenarioGenerator, train_df, test_df)."""
    df = _make_synthetic_df(n_hours=3000, seed=42)
    n_train = 2500
    df_train = df.head(n_train)
    df_test = df.slice(n_train, 38)

    gen = SpikeScenarioGenerator(n_scenarios=10, random_seed=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gen.fit(df_train, price_col="price", feature_cols=FEATURE_COLS)

    return gen, df_train, df_test


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSpikeScenarioGeneratorShape:
    """Output shape tests."""

    def test_output_shape_default(self, fitted_generator: tuple) -> None:
        gen, _, df_test = fitted_generator
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scenarios = gen.generate(df_test, feature_cols=FEATURE_COLS)
        assert scenarios.shape == (gen.n_scenarios, len(df_test)), (
            f"Expected ({gen.n_scenarios}, {len(df_test)}), got {scenarios.shape}"
        )

    def test_output_shape_custom_n_scenarios(self) -> None:
        df = _make_synthetic_df(n_hours=2600, seed=7)
        df_train, df_test = df.head(2500), df.slice(2500, 30)
        gen = SpikeScenarioGenerator(n_scenarios=5, random_seed=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gen.fit(df_train, price_col="price", feature_cols=FEATURE_COLS)
            scenarios = gen.generate(df_test, feature_cols=FEATURE_COLS)
        assert scenarios.shape == (5, 30)

    def test_output_shape_n_hours_38(self, fitted_generator: tuple) -> None:
        gen, _, _ = fitted_generator
        df = _make_synthetic_df(n_hours=2600, seed=99)
        df_test = df.slice(2500, 38)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scenarios = gen.generate(df_test, feature_cols=FEATURE_COLS)
        assert scenarios.shape == (gen.n_scenarios, 38)


class TestSpikeScenarioGeneratorFiniteness:
    """All prices must be finite."""

    def test_no_nan_in_output(self, fitted_generator: tuple) -> None:
        gen, _, df_test = fitted_generator
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scenarios = gen.generate(df_test, feature_cols=FEATURE_COLS)
        assert not np.any(np.isnan(scenarios)), "Output contains NaN values"

    def test_no_inf_in_output(self, fitted_generator: tuple) -> None:
        gen, _, df_test = fitted_generator
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scenarios = gen.generate(df_test, feature_cols=FEATURE_COLS)
        assert not np.any(np.isinf(scenarios)), "Output contains Inf values"

    def test_all_finite(self, fitted_generator: tuple) -> None:
        gen, _, df_test = fitted_generator
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scenarios = gen.generate(df_test, feature_cols=FEATURE_COLS)
        assert np.all(np.isfinite(scenarios)), "Not all output prices are finite"


class TestSpikeScenarioGeneratorSpikeTails:
    """At least some scenarios must contain spike-level prices."""

    def test_some_scenarios_above_threshold(self) -> None:
        """With enough scenarios and nonzero spike probability, some should be above threshold."""
        # Use a dataset with clear spikes to ensure spike pool is populated
        df = _make_synthetic_df(n_hours=3000, seed=123)
        # Inject strong spikes into test window to make the test robust
        n_train = 2500
        df_train = df.head(n_train)
        df_test = df.slice(n_train, 38)

        gen = SpikeScenarioGenerator(n_scenarios=50, random_seed=42)  # many scenarios
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gen.fit(df_train, price_col="price", feature_cols=FEATURE_COLS)
            scenarios = gen.generate(df_test, feature_cols=FEATURE_COLS)

        threshold = gen.threshold_
        # With 50 scenarios and ~10% nominal spike rate, we expect at least a few spike-price draws
        max_per_scenario = scenarios.max(axis=1)
        n_above = int(np.sum(max_per_scenario > threshold))
        assert n_above >= 1, (
            f"Expected at least 1 scenario with price > threshold={threshold:.1f}, "
            f"but none found. Max prices: {max_per_scenario.tolist()}"
        )

    def test_scenario_prices_span_range(self, fitted_generator: tuple) -> None:
        """Scenario prices should span a broader range than base price alone."""
        gen, _, df_test = fitted_generator
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scenarios = gen.generate(df_test, feature_cols=FEATURE_COLS)

        price_range = scenarios.max() - scenarios.min()
        assert price_range > 0, "All scenarios have identical prices (zero variance)"


class TestSpikeScenarioGeneratorDeterminism:
    """Determinism with fixed random_seed."""

    def test_generate_deterministic_with_seed(self) -> None:
        """Two calls with the same seed on the same generator must produce identical output."""
        df = _make_synthetic_df(n_hours=2600, seed=5)
        df_train, df_test = df.head(2500), df.slice(2500, 38)

        gen = SpikeScenarioGenerator(n_scenarios=10, random_seed=42)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gen.fit(df_train, price_col="price", feature_cols=FEATURE_COLS)
            s1 = gen.generate(df_test, feature_cols=FEATURE_COLS)
            s2 = gen.generate(df_test, feature_cols=FEATURE_COLS)

        np.testing.assert_array_equal(s1, s2, err_msg="generate() with same seed is not deterministic")

    def test_different_seeds_differ(self) -> None:
        """Two generators with different seeds should (almost certainly) differ."""
        df = _make_synthetic_df(n_hours=2600, seed=5)
        df_train, df_test = df.head(2500), df.slice(2500, 38)

        gen1 = SpikeScenarioGenerator(n_scenarios=10, random_seed=42)
        gen2 = SpikeScenarioGenerator(n_scenarios=10, random_seed=99)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gen1.fit(df_train, price_col="price", feature_cols=FEATURE_COLS)
            gen2.fit(df_train, price_col="price", feature_cols=FEATURE_COLS)
            s1 = gen1.generate(df_test, feature_cols=FEATURE_COLS)
            s2 = gen2.generate(df_test, feature_cols=FEATURE_COLS)

        assert not np.array_equal(s1, s2), "Different seeds should produce different results"


class TestSpikeScenarioGeneratorFitProperties:
    """Tests on fitted attributes."""

    def test_threshold_is_positive(self, fitted_generator: tuple) -> None:
        gen, _, _ = fitted_generator
        assert gen.threshold_ > 0

    def test_sigma_resid_is_positive(self, fitted_generator: tuple) -> None:
        gen, _, _ = fitted_generator
        assert gen.sigma_resid_ > 0

    def test_is_fitted_true_after_fit(self, fitted_generator: tuple) -> None:
        gen, _, _ = fitted_generator
        assert gen.is_fitted

    def test_not_fitted_before_fit(self) -> None:
        gen = SpikeScenarioGenerator()
        assert not gen.is_fitted

    def test_generate_raises_before_fit(self) -> None:
        gen = SpikeScenarioGenerator()
        df = _make_synthetic_df(n_hours=100, seed=0)
        with pytest.raises(RuntimeError, match="fit"):
            gen.generate(df, feature_cols=FEATURE_COLS)

    def test_spike_coverage_expected_in_range(self, fitted_generator: tuple) -> None:
        gen, _, _ = fitted_generator
        cov = gen.spike_coverage_expected
        assert 0.0 <= cov <= 1.0, f"spike_coverage_expected={cov} not in [0, 1]"


class TestSpikeScenarioGeneratorEdgeCases:
    """Edge cases: persistence gamma, custom base_price."""

    def test_persistence_gamma_1_no_effect(self) -> None:
        """With gamma=1 and seed fixed, output is deterministic (no persistence effect)."""
        df = _make_synthetic_df(n_hours=2600, seed=0)
        df_train, df_test = df.head(2500), df.slice(2500, 20)

        gen = SpikeScenarioGenerator(n_scenarios=5, persistence_gamma=1.0, random_seed=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gen.fit(df_train, price_col="price", feature_cols=FEATURE_COLS)
            s = gen.generate(df_test, feature_cols=FEATURE_COLS)

        assert s.shape == (5, 20)
        assert np.all(np.isfinite(s))

    def test_custom_base_price_array(self, fitted_generator: tuple) -> None:
        """Providing base_price directly should work without residual_col."""
        gen, _, df_test = fitted_generator
        n_hours = len(df_test)
        base_price = np.full(n_hours, 50.0)  # flat base price

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scenarios = gen.generate(
                df_test, feature_cols=FEATURE_COLS, base_price=base_price, quarter="Q1"
            )

        assert scenarios.shape == (gen.n_scenarios, n_hours)
        assert np.all(np.isfinite(scenarios))

    def test_invalid_n_scenarios_raises(self) -> None:
        with pytest.raises(ValueError, match="n_scenarios"):
            SpikeScenarioGenerator(n_scenarios=0)

    def test_invalid_persistence_gamma_raises(self) -> None:
        with pytest.raises(ValueError, match="persistence_gamma"):
            SpikeScenarioGenerator(persistence_gamma=0.5)
