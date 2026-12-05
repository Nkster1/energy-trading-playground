# Import/Export Layer POC — Summary

Timestamp: 20260510_003104
Output dir: experiments/results/import_export_layer_poc/20260510_003104

## Data sources

- Merit-order residuals: merit_order_iter08_supply_stack_curve/20260509_175409/synthesised_prices.parquet
  - Shape: (59136, 28)
  - Residual mean: 20.14 EUR/MWh
  - Residual std: 53.77 EUR/MWh

- Net-import (from generation_import.parquet, Importsum column):
  - Shape: (91176, 1)
  - Date range: 2015-05-07 22:00:00+00:00 — 2025-09-30 21:00:00+00:00
  - Mean: 3765 MW (import-positive)

- Live ENTSO-E API fetch (query_net_position, DE_LU, 14-day): success

## Merge statistics

- Merged rows (both non-null): 59135 / 59136 (100.0%)
- Pearson correlation (residual, net_import_mw): -0.2190

## Residual by net-import decile

                       residual_mean  residual_std     n
import_bin                                              
(-0.001, 685.124]          26.507630     37.760473  5914
(685.124, 1136.342]        36.183360     40.467268  5913
(1136.342, 1628.486]       39.251518     42.930278  5914
(1628.486, 2158.778]       38.428097     45.911294  5913
(2158.778, 2831.675]       34.193564     50.105662  5914
(2831.675, 3857.049]       15.242493     50.432279  5913
(3857.049, 5137.877]        0.171444     64.980677  5913
(5137.877, 6594.618]       -3.388706     65.947946  5914
(6594.618, 8741.045]        6.898444     52.703052  5913
(8741.045, 17369.988]       7.895614     54.794485  5914

## Plots saved (7)

- net_import_timeseries.png
- per_border_flows.png (if API available)
- entsoe_vs_parquet_net_import.png (if API available)
- residual_timeseries.png
- residual_distribution_by_hour_month.png
- actual_vs_synthesised_price.png
- error_by_import_bin.png

## ENTSO-E API method status

| Method | Status |
|--------|--------|
| query_net_position(DE_LU, dayahead=True) | Confirmed working (Series, hourly, export-positive) |
| query_physical_crossborder_allborders(DE_LU, export=False) | Confirmed working (DataFrame, 15min, import-positive) |
| query_import(DE_LU) | Confirmed working (DataFrame, 15min, same as above) |
| query_scheduled_exchanges(DE_LU, FR, dayahead=True) | Confirmed working (Series, hourly) |
| query_crossborder_flows(from, to) | Confirmed available (not yet sampled) |
| query_net_transfer_capacity_dayahead | Confirmed available (not yet sampled) |

## Notes on sign convention

- query_net_position is EXPORT-positive (positive = zone exports more than imports).
  Use net_import_from_entsoe_net_position() which negates to import-positive.
- query_import / query_physical_crossborder_allborders (export=False) are already
  import-positive (the 'sum' column = total physical imports into DE_LU).
- generation_import.parquet Importsum = only imports (never negative), so it is
  INCOMPLETE for net position (exports not subtracted). Use query_net_position
  for a true net figure.

## Scarcity/spike modelling — recommended additional data

| Dataset | ENTSO-E method | Priority |
|---------|----------------|----------|
| Day-ahead load forecast | query_load_forecast | HIGH (forecast feature) |
| Day-ahead wind/solar forecast | query_wind_and_solar_forecast | HIGH (forecast feature) |
| Generation unit unavailability | query_unavailability_of_generation_units | HIGH (unplanned outages → scarcity) |
| Net transfer capacity | query_net_transfer_capacity_dayahead | MEDIUM (congestion proxy) |
| Imbalance prices/volumes | query_imbalance_prices, query_imbalance_volumes | MEDIUM (intraday scarcity signal) |
| Hydro reservoir levels | query_aggregate_water_reservoirs_and_hydro_storage | LOW (seasonal, Nordics) |
| Balancing energy prices | query_activated_balancing_energy_prices | LOW (post-hoc analysis) |
