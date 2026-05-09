"""Supply-stack construction and deterministic merit-order price synthesis."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from math import isfinite

DEFAULT_DISPATCHABLE_ORDER: tuple[str, ...] = (
    "gen_lignite",
    "gen_hard_coal",
    "gen_fossil_gas",
    "gen_coal_gas",
    "gen_oil",
)


@dataclass(frozen=True)
class SupplyStack:
    """One time slice of available supply, ordered by marginal cost."""

    timestamp: datetime
    layers: list[tuple[str, float, float]]
    # Each layer is (plant_type, cumulative_capacity_mw, marginal_cost_eur_per_mwh).


def _validate_non_negative_finite(value: float, name: str) -> float:
    if not isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return float(value)


def build_supply_stack(
    timestamp: datetime,
    renewable_supply_mw: Mapping[str, float],
    dispatchable_capacity_mw: Mapping[str, float],
    plant_marginal_costs: Mapping[str, float],
    *,
    dispatchable_order: Sequence[str] = DEFAULT_DISPATCHABLE_ORDER,
    renewable_marginal_cost_eur_per_mwh: float = 0.0,
) -> SupplyStack:
    """Build an ordered supply stack for one timestamp.

    Renewables are inserted first at the supplied renewable marginal cost, using the
    generation available at that timestamp. Dispatchable layers are then inserted in
    `dispatchable_order` using available capacity and plant-specific marginal costs.
    """

    cumulative_mw = 0.0
    layers: list[tuple[str, float, float]] = []

    for plant_type in sorted(renewable_supply_mw):
        available_mw = _validate_non_negative_finite(renewable_supply_mw[plant_type], plant_type)
        if available_mw == 0:
            continue
        cumulative_mw += available_mw
        layers.append((plant_type, cumulative_mw, float(renewable_marginal_cost_eur_per_mwh)))

    for plant_type in dispatchable_order:
        available_mw = _validate_non_negative_finite(
            dispatchable_capacity_mw.get(plant_type, 0.0),
            plant_type,
        )
        if available_mw == 0:
            continue
        if plant_type not in plant_marginal_costs:
            raise KeyError(f"Missing marginal cost for dispatchable plant {plant_type!r}")
        marginal_cost = float(plant_marginal_costs[plant_type])
        if not isfinite(marginal_cost):
            raise ValueError(f"Marginal cost for {plant_type!r} must be finite")
        cumulative_mw += available_mw
        layers.append((plant_type, cumulative_mw, marginal_cost))

    if not layers:
        raise ValueError("Supply stack must contain at least one non-zero layer")

    return SupplyStack(timestamp=timestamp, layers=layers)


def synthesise_price(
    stack: SupplyStack,
    demand_mw: float,
    *,
    scarcity_price_eur_per_mwh: float | None = None,
) -> float:
    """Intersect demand with the supply stack and return the marginal layer cost."""

    demand = _validate_non_negative_finite(demand_mw, "demand_mw")
    for _plant_type, cumulative_capacity_mw, marginal_cost in stack.layers:
        if demand <= cumulative_capacity_mw:
            return marginal_cost

    if scarcity_price_eur_per_mwh is not None:
        if not isfinite(scarcity_price_eur_per_mwh):
            raise ValueError("scarcity_price_eur_per_mwh must be finite")
        return float(scarcity_price_eur_per_mwh)

    return float(stack.layers[-1][2])


def marginal_layer(stack: SupplyStack, demand_mw: float) -> str:
    """Return the plant type that sets the price for a demand level."""

    demand = _validate_non_negative_finite(demand_mw, "demand_mw")
    for plant_type, cumulative_capacity_mw, _marginal_cost in stack.layers:
        if demand <= cumulative_capacity_mw:
            return plant_type
    return "scarcity"
