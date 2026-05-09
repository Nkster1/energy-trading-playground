"""Tests for merit_order/supply_stack.py."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from energy_trading.merit_order.supply_stack import build_supply_stack, marginal_layer, synthesise_price


def _stack():
    return build_supply_stack(
        timestamp=datetime(2025, 1, 1, tzinfo=UTC),
        renewable_supply_mw={"gen_solar": 100.0, "gen_wind_onshore": 200.0},
        dispatchable_capacity_mw={"gen_lignite": 300.0, "gen_fossil_gas": 400.0},
        plant_marginal_costs={"gen_lignite": 80.0, "gen_hard_coal": 110.0, "gen_fossil_gas": 150.0},
    )


def test_build_supply_stack_orders_renewables_then_dispatchables() -> None:
    stack = _stack()
    assert [layer[0] for layer in stack.layers] == [
        "gen_solar",
        "gen_wind_onshore",
        "gen_lignite",
        "gen_fossil_gas",
    ]
    assert [layer[1] for layer in stack.layers] == [100.0, 300.0, 600.0, 1000.0]


def test_synthesise_price_returns_renewable_cost_when_demand_inside_renewables() -> None:
    assert synthesise_price(_stack(), 250.0) == 0.0


def test_synthesise_price_returns_dispatchable_marginal_cost() -> None:
    stack = _stack()
    assert synthesise_price(stack, 500.0) == 80.0
    assert synthesise_price(stack, 800.0) == 150.0


def test_synthesise_price_uses_scarcity_price_when_demand_exceeds_stack() -> None:
    assert synthesise_price(_stack(), 1_100.0, scarcity_price_eur_per_mwh=500.0) == 500.0


def test_marginal_layer_names_price_setting_plant() -> None:
    stack = _stack()
    assert marginal_layer(stack, 50.0) == "gen_solar"
    assert marginal_layer(stack, 250.0) == "gen_wind_onshore"
    assert marginal_layer(stack, 700.0) == "gen_fossil_gas"
    assert marginal_layer(stack, 1_100.0) == "scarcity"


def test_negative_supply_raises() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        build_supply_stack(
            timestamp=datetime(2025, 1, 1, tzinfo=UTC),
            renewable_supply_mw={"gen_solar": -1.0},
            dispatchable_capacity_mw={},
            plant_marginal_costs={},
        )


def test_missing_dispatchable_cost_raises() -> None:
    with pytest.raises(KeyError, match="gen_lignite"):
        build_supply_stack(
            timestamp=datetime(2025, 1, 1, tzinfo=UTC),
            renewable_supply_mw={},
            dispatchable_capacity_mw={"gen_lignite": 100.0},
            plant_marginal_costs={},
        )


def test_empty_stack_raises() -> None:
    with pytest.raises(ValueError, match="at least one"):
        build_supply_stack(
            timestamp=datetime(2025, 1, 1, tzinfo=UTC),
            renewable_supply_mw={},
            dispatchable_capacity_mw={},
            plant_marginal_costs={},
        )
