"""Linear/tree forecasting models that implement IForecaster."""

from energy_trading.forecast.models.linear.random_forest_forecaster import RandomForestForecaster
from energy_trading.forecast.models.linear.ridge_forecaster import RidgeForecaster

__all__ = ["RandomForestForecaster", "RidgeForecaster"]
