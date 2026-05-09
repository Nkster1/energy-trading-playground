"""
Plant taxonomy — single source of truth for which columns belong to which category.

Used by all iterations of the merit-order modeling direction.
"""

from __future__ import annotations

# Renewables — uncensored, weather-driven, marginal cost ~0
# NOTE (iter 2): gen_waste empirically showed r=+0.158 vs price (borderline CENSORED).
# This is most likely due to partial dispatch flexibility in some waste-incineration plants
# and/or must-run obligations that make dispatch weakly correlated with price.
# Conservative treatment: keep as UNCENSORED to avoid feedback loops in the forecaster.
# Revisit if iter 5 residual analysis shows systematic bias.
RENEWABLES_UNCENSORED: list[str] = [
    "gen_solar",
    "gen_wind_onshore",
    "gen_wind_offshore",
    "gen_hydro_run_of_river",
    "gen_biomass",
    "gen_waste",
    "gen_other_renewable",
    "gen_geothermal",
]

# Dispatchable fossils — censored by demand, ordered roughly by marginal cost
DISPATCHABLE_FOSSILS: list[str] = [
    "gen_lignite",        # cheapest fossil
    "gen_hard_coal",
    "gen_fossil_gas",
    "gen_oil",            # peaker, rarely dispatched
    "gen_coal_gas",       # industrial coke gas, niche
]

# Storage / flexible — bidirectional, treat separately
FLEXIBLE: list[str] = ["gen_hydro_pumped", "gen_hydro_reservoir"]

# Special: structurally extinct after 2023-04-15
NUCLEAR: list[str] = ["gen_nuclear"]
NUCLEAR_CUTOFF: str = "2023-04-15"

# All plant gen columns (ordered: renewables → flexible → fossils → nuclear)
ALL_PLANT_TYPES: list[str] = RENEWABLES_UNCENSORED + FLEXIBLE + DISPATCHABLE_FOSSILS + NUCLEAR

# Capacity column names follow the same naming convention: cap_<plant>
def gen_to_cap(gen_col: str) -> str:
    """Convert a gen_* column name to the corresponding cap_* column name."""
    return gen_col.replace("gen_", "cap_", 1)


def cap_to_gen(cap_col: str) -> str:
    """Convert a cap_* column name to the corresponding gen_* column name."""
    return cap_col.replace("cap_", "gen_", 1)
