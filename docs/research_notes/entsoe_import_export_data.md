# ENTSO-E Import/Export Data — Research Notes

**Date:** 2026-05-10
**Task:** 001 — ENTSO-E Import/Export Data Discovery + Residual Layer POC

---

## 1. API methods tested

### Confirmed working (live tests with DE_LU, Jan 2023)

| Method | Return type | Frequency | Sign | Notes |
|--------|-------------|-----------|------|-------|
| `query_net_position(DE_LU, dayahead=True)` | `pd.Series` | Hourly | **Export-positive** (positive = more exports than imports) | Must negate for import-positive convention |
| `query_physical_crossborder_allborders(DE_LU, export=False)` | `pd.DataFrame` | 15-min (mixed) | Import-positive per border | Columns: AT, BE, CH, CZ, DK_1, DK_2, FR, NO_2, NL, PL, SE_4, sum |
| `query_import(DE_LU)` | `pd.DataFrame` | 15-min | Import-positive | Same output as above |
| `query_scheduled_exchanges(DE_LU, FR, dayahead=True)` | `pd.Series` | Hourly | From→To positive | One pair at a time |

### Confirmed available (not yet sampled in this task)

| Method | Notes |
|--------|-------|
| `query_crossborder_flows(from, to)` | Physical, one pair at a time |
| `query_net_transfer_capacity_dayahead(from, to)` | Day-ahead NTC per border |
| `query_generation_import(DE_LU)` | Generation + imports combined |

### Not found / not applicable

| Method | Notes |
|--------|-------|
| `query_unavailability_transmission` | Requires (from, to) pair — usable per border |

---

## 2. Area codes for DE_LU neighbourhood

Confirmed via `entsoe.mappings.Area`:
- `DE_LU` — Germany-Luxembourg (current bidding zone, post-2019)
- `DE_AT_LU` — legacy zone used before 2019 price-zone split
- Neighbours: `AT`, `BE`, `CH`, `CZ`, `DK_1`, `DK_2`, `FR`, `NL`, `NO_2`, `PL`, `SE_4`

---

## 3. Sign convention

The ENTSO-E API uses **export-positive** convention for `query_net_position`:
- positive value = zone exports more than it imports
- DE_LU in Jan 2023: mean net position ≈ +5892 MW (net exporter)

The `standardise_net_import()` / `net_import_from_entsoe_net_position()` wrappers
negate this to **import-positive** for consistency with the merit-order pipeline.

`query_import` and `query_physical_crossborder_allborders(export=False)` are already
import-positive (only import flows, never negative).

---

## 4. Existing cache: generation_import.parquet

The file `data/external/api/generation_import.parquet` contains:
- 245,651 rows at 15-minute resolution (2015-05-08 to 2025-09-30)
- `Importsum` column = total physical imports (never negative)
- This is **one-sided** (imports only, no export data), so it is **not** a net position.

For the causal merit-order model, `query_net_position` should be the production input.

---

## 5. POC residual analysis

| Metric | Value |
|--------|-------|
| Pearson corr(residual, Importsum) | -0.219 |
| Merit-order residual mean | +20.14 EUR/MWh |
| Merit-order residual std | 53.77 EUR/MWh |
| Low import (0–685 MW) residual mean | +26.5 EUR/MWh |
| High import (>5138 MW) residual mean | -3.4 EUR/MWh |

Key findings:
- There is a **moderate negative correlation** between the import proxy and the
  residual: when imports are low, the synthesised price undershoots actual price
  (residual is more positive); when imports are high, the residual is close to zero.
- This suggests that domestic scarcity (low import regime) is not captured by
  the current merit-order synthesis. High imports suppress scarcity.
- The Importsum proxy is one-sided. True net position (query_net_position) would
  be more informative.

---

## 6. Recommended production inputs

### HIGH priority
1. **`query_net_position(DE_LU, dayahead=True)`** — True net position for each
   delivery hour. Should be added as a `NetPositionDataset` in `entsoe_datasets.py`.
2. **`query_load_forecast(DE_LU)`** — Day-ahead load forecast (no time-travel).
3. **`query_wind_and_solar_forecast(DE_LU)`** — Day-ahead renewable forecast.
4. **`query_unavailability_of_generation_units(DE_LU)`** — Planned and unplanned
   outages → key driver of scarcity spikes.

### MEDIUM priority
5. **`query_net_transfer_capacity_dayahead(from, to)`** — Congestion proxy;
   binding NTC → price divergence between zones.
6. **`query_imbalance_prices / query_imbalance_volumes`** — Real-time scarcity signal.

### LOW priority (useful for seasonal / Nordics modelling)
7. **`query_aggregate_water_reservoirs_and_hydro_storage`** — Hydro stored energy
   in Nordic/Alpine neighbours affects DE_LU import flows.
8. **`query_activated_balancing_energy_prices`** — Post-hoc analysis only.

---

## 7. Implementation notes

- `standardise_net_import()` handles pandas Series/DataFrame and Polars DataFrame input.
- 15-min resolution is automatically resampled to hourly (`resample("h").mean()`).
- UTC is enforced on the output timestamp column.
- No future data is used; the function only standardises historical/realised flows.
- Convenience wrappers:
  - `net_import_from_entsoe_net_position()` — negates for import-positive
  - `net_import_from_entsoe_import()` — passes sum through unchanged
  - `infer_net_import_from_generation_import_parquet()` — parquet cache shortcut

---

## 8. Files

| File | Purpose |
|------|---------|
| `src/energy_trading/merit_order/import_export_layer.py` | Standardisation layer |
| `tests/test_import_export_layer.py` | Unit tests (41 passing) |
| `tests/test_entsoe_crossborder_dataset.py` | API shape + mock tests (41 passing) |
| `experiments/merit_order_import_export_layer_poc.py` | POC experiment script |
| `experiments/results/import_export_layer_poc/<timestamp>/` | Plots and summary |
