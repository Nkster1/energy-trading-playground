# German Electricity Pricing: Causal Relationships and Feature Dependencies

## Overview

This document outlines the key causal relationships and dependencies between electricity market variables that drive day-ahead price formation in the German electricity market. Understanding these relationships is crucial for effective feature engineering in price forecasting models for the German/Luxembourg bidding zone.

## Core Causal Framework

### Merit Order Principle

Electricity prices are determined by the **merit order** - power plants are dispatched in order of increasing marginal costs:

```
German Merit Order (Post-Nuclear Phase-out):
Low Cost → High Cost
Renewables (€0-10/MWh) → Lignite → Hard Coal → Gas → Oil → Peak Load
```

**Key German Context**:
- **Nuclear phase-out completed**: Last plants shut down in 2023
- **Lignite still significant**: Brown coal remains important baseload
- **High renewable penetration**: Wind and solar can dominate supply
- **Gas as flexibility provider**: Crucial for balancing renewable variability

The **marginal plant** (last plant dispatched) sets the market clearing price for all generators.

## Primary Causal Relationships

### 1. Supply-Demand Balance → Price

**Core Relationship**: `Demand - Supply = Net Position → Price`

- **Excess Demand** (Demand > Supply): Price ↑ (scarcity pricing)
- **Excess Supply** (Supply > Demand): Price ↓ (potential negative prices)
- **Perfect Balance**: Price = marginal cost of last dispatched unit

### 2. Net Load: The Key Driver

**Definition**:
```
Net Load = Forecasted Demand - (Wind Generation + Solar Generation)
```

**Why Critical**:
- Represents demand that must be met by **dispatchable** (controllable) plants
- Direct relationship: **Higher Net Load → Higher Prices**
- Most predictive single feature for electricity prices

**Causal Chain**:
```
Net Load ↑ → More expensive plants dispatched → Price ↑
Net Load ↓ → Only cheap plants needed → Price ↓
```

### 3. Renewable Generation Impact

#### Wind Generation (German Specifics)
- **Onshore Dominance**: Large onshore wind capacity across northern Germany
- **Offshore Growth**: North Sea and Baltic Sea wind farms increasing
- **Regional Effects**: High wind in north → transmission bottlenecks → regional price differences
- **Weather Patterns**: Atlantic weather systems drive wind variability
- **Negative Correlation**: Wind ↑ → Price ↓ (can cause negative prices)

#### Solar Generation (German Characteristics)
- **Moderate Irradiance**: Lower solar potential compared to southern Europe
- **Winter Challenge**: Minimal solar generation in winter months (Dec-Feb)
- **Midday Effect**: Solar peak around 12-14h reduces midday prices
- **Seasonal Extreme**: High summer production vs. near-zero winter contribution
- **Grid Distribution**: Distributed across all regions, less transmission issues than wind

### 4. Demand Patterns

#### German Load Characteristics
- **Industrial Dominance**: ~45% industrial consumption (manufacturing, chemicals)
- **Moderate Weather Sensitivity**: Heating demand in winter, limited cooling demand
- **Energy Intensive Industries**: Steel, chemicals, aluminum → high baseload
- **Predictable Patterns**: Strong daily and weekly cycles due to industrial activity

#### German-Specific Demand Factors
- **Heating Dominance**: Gas heating increases winter electricity demand indirectly
- **Limited Air Conditioning**: Cooling demand much lower than Mediterranean countries
- **Industrial Schedules**: Strong weekday/weekend differences
- **Christmas/New Year**: Significant demand drops during holidays
- **Temperature Sensitivity**:
  - Winter: Each degree below 15°C increases demand
  - Summer: Minimal cooling demand compared to US/Southern Europe

### 5. German Conventional Generation

#### Lignite (Brown Coal)
- **Role**: Baseload generation, difficult to ramp quickly
- **Cost Structure**: Low fuel cost + high carbon cost (EU ETS)
- **German Specifics**: Large lignite plants in eastern Germany (Lausitz, Rheinland)
- **Phase-out Timeline**: Gradual reduction, complete phase-out by 2038

#### Hard Coal
- **Flexibility**: More flexible than lignite, faster ramping
- **Import Dependency**: Coal imported globally, price volatility
- **Declining Role**: Many plants converted to gas or closed
- **Carbon Intensive**: High EU ETS costs make it expensive

#### Gas Plants
- **Critical Flexibility**: Primary balancing power for renewables
- **Types**: Combined cycle (CCGT) for baseload, open cycle (OCGT) for peaks
- **Price Setting**: Often marginal plant, gas price directly affects electricity price
- **Russian Dependency**: Gas supply security affects pricing (especially post-2022)

#### Pumped Hydro Storage
- **Limited Capacity**: Mountainous regions in south (Alps, Black Forest)
- **Arbitrage Role**: Buy low (renewable peaks), sell high (peaks)
- **Grid Services**: Frequency regulation and balancing

### 6. German Cross-Border Trading

#### Interconnectors (Key Trading Partners)
- **France**: Large nuclear capacity → imports during French production
- **Netherlands**: Gas-heavy system → trading based on gas prices
- **Austria**: Shared bidding zone until 2018, still closely coupled
- **Poland**: Coal-heavy system, different price dynamics
- **Czech Republic**: Similar generation mix, price coupling
- **Denmark/Sweden**: High wind penetration, weather-correlated trading

#### Cross-Border Flow Patterns
- **North → South**: German wind surplus exported to Austria/Switzerland
- **West → East**: French nuclear imports during peak demand
- **Price Convergence**: Interconnectors equalize prices when capacity available
- **Congestion Effects**: Transmission limits can cause German price premiums

## Derived Feature Relationships

### 1. Renewable Share
```
Renewable Share = (Wind + Solar + Hydro) / Total Generation
```
- **Price Volatility**: Higher renewable share → Higher price volatility
- **Negative Prices**: Very high renewable share can cause negative prices

### 2. Residual Demand
```
Residual Demand = Total Demand - Must-Run Generation (Nuclear, Renewables)
```
- Similar to Net Load but includes all inflexible generation
- Represents flexible demand that can be met by dispatchable plants

### 3. Load Factor
```
Load Factor = Current Load / Peak Load (rolling period)
```
- Indicates system stress
- High load factor → Approaching capacity limits → Price spikes

### 4. Renewable Forecast Accuracy
```
RE Forecast Error = Actual Renewable - Forecasted Renewable
```
- Positive errors (over-forecasting) → Lower actual prices than expected
- Negative errors (under-forecasting) → Higher actual prices than expected

## Time-Dependent Relationships

### German Hourly Patterns
- **Morning Ramp**: 6-9 AM → Industrial start-up → Demand ↑ → Price ↑
- **Midday Dip**: 11-15h → Solar peak → Renewables ↑ → Price ↓ (can go negative)
- **Evening Peak**: 18-20h → Residential + remaining industrial → Demand ↑, Solar ↓ → Price ↑↑
- **Night Valley**: 23-5h → Low demand → Price ↓

### German Seasonal Effects
- **Winter**:
  - High heating demand (indirect electricity impact)
  - Minimal solar generation → Higher reliance on conventional
  - More volatile prices due to weather dependence
- **Summer**:
  - Lower overall demand (limited cooling)
  - High solar generation → Midday price suppression
  - Potential for negative prices during sunny, windy days
- **Spring/Autumn**: Optimal renewable conditions with moderate demand

### German Weekly Cycles
- **Weekdays**: Strong industrial activity → Higher baseload → Higher prices
- **Weekends**: Industrial shutdowns → Lower demand → Lower prices
- **German Holidays**: Extensive holiday periods → Significant demand drops
- **Bridge Days**: Germans take long weekends → Industrial pattern disruption

## External Factors

### German-Specific External Factors

#### Fuel and Carbon Prices
- **TTF Gas Prices**: Dutch gas hub prices directly impact German gas plants
- **EU ETS Carbon Prices**: Major cost component for coal/lignite plants
- **Coal Import Prices**: Less impact due to declining coal capacity
- **Russian Gas Crisis (2022-)**: Structural shift in gas pricing and availability

#### German Weather Impacts
- **Temperature**:
  - Winter heating demand drives electricity consumption
  - Summer cooling demand minimal compared to southern climates
  - Critical threshold around 15°C for heating
- **Wind Patterns**:
  - Atlantic weather systems drive wind generation
  - North Sea storms can cause wind curtailment
  - Seasonal wind patterns (higher in winter)
- **Solar Irradiance**:
  - Strong seasonal variation (summer 10x winter)
  - Cloud patterns affect daily volatility
  - Limited impact in winter months

## Non-Linear Relationships

### Extreme Events
- **Scarcity Pricing**: When capacity is tight, small demand increases → Large price spikes
- **Negative Prices**: When renewables exceed demand and plants cannot shut down quickly

### Threshold Effects
- **Capacity Margins**: Price behavior changes dramatically near capacity limits
- **Interconnector Limits**: Price coupling breaks when transmission is congested

## Implications for Feature Engineering

### Most Important Features for German Market (Ranked)
1. **Net Load** - Single most predictive feature (Demand - Wind - Solar)
2. **Hour of Day** - Strong industrial daily patterns
3. **Wind Generation** - High capacity, high volatility
4. **Solar Generation** - Seasonal extreme variation
5. **Day of Week** - Industrial vs. weekend patterns
6. **TTF Gas Prices** - Gas plants often marginal
7. **Temperature** - Winter heating demand
8. **Previous Prices** - Market persistence
9. **EU ETS Carbon Prices** - Coal/lignite cost impact
10. **Cross-border Flows** - Neighboring market integration

### Derived Features to Engineer
- Net Load (critical)
- Renewable penetration rate
- Load factor
- Rolling volatility measures
- Forecast errors (if available)
- Cross-border flow indicators
- Storage state of charge

### Non-Linear Transformations
- Log transforms for highly skewed variables
- Squared terms for threshold effects
- Interaction terms between renewables and demand
- Regime indicators (high/low renewable periods)

This causal framework provides the foundation for systematic feature engineering that captures the true drivers of electricity price formation.