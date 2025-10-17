import matplotlib.pyplot as plt


def plot_charge_discharge(result, forecasts, batteries, scenario=0):
    """
    For each battery, plot the charge and discharge schedule over time
    for the given scenario index.

    Parameters
    ----------
    result : OptimizationResult
        The output from BatteryOptimizer.solve().
    forecasts : List[ForecastSeries]
        The list of ForecastSeries (each one a scenario).
    batteries : List[BatterySpec]
        The list of battery specs, same order used to build the model.
    scenario : int
        Which forecast/scenario to plot (default 0).
    """
    # Grab & re‐index the time grid exactly as the model saw it:
    df = forecasts[scenario].forecast_df
    times = df["ds"]

    # For each battery, gather your h‐indices from the result dict keys:
    n_horizons = len(times)
    for b, spec in enumerate(batteries):
        # find all h for which (scenario, b, h) exists in charge:
        hs = sorted(h for (s, bb, h) in result.charge.keys() if s == scenario and bb == b)

        soc_cals = [result.soc.get((scenario, b, h), 0.0) for h in range(n_horizons)]

        # Build aligned series (fill missing with 0)
        charge_vals = [result.charge.get((scenario, b, h), 0.0) for h in range(n_horizons)]
        discharge_vals = [result.discharge.get((scenario, b, h), 0.0) for h in range(n_horizons)]

        plt.figure(figsize=(10, 4))
        plt.plot(hs, charge_vals, label="Charge (MW)")
        plt.plot(hs, discharge_vals, label="Discharge (MW)")
        plt.title(f"Battery “{spec.name}” – Scenario {scenario}")
        plt.xlabel("Time")
        plt.ylabel("Power (MW)")
        plt.legend(loc="upper right")
        plt.tight_layout()
        plt.show()

        plt.plot(hs, soc_cals, label="SOC")
        plt.title(f"Battery “{spec.name}” SOC – Scenario {scenario}")
        plt.xlabel("Time")
        plt.ylabel("Power (MW)")
        plt.legend(loc="upper right")
        plt.tight_layout()
        plt.show()
