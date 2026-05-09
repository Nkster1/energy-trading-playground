"""Merit-order modeling package — supply stack, curve fitting, price synthesis."""

from energy_trading.merit_order.supply_stack import SupplyStack, build_supply_stack, marginal_layer, synthesise_price

__all__ = ["SupplyStack", "build_supply_stack", "marginal_layer", "synthesise_price"]
