# German Electricity Market: Feature Engineering Strategy

## Available Raw Data Analysis

### Data Sources Overview
- **Price Data**: Hourly day-ahead prices (Germany/Luxembourg + neighboring countries)
- **Generation Data**: 15-minute actual generation by technology
- **Consumption Data**: 15-minute actual consumption and residual load
- **Capacity Data**: Annual installed capacity by technology

### Data Frequency Alignment
- **Target**: Price (hourly)
- **Features**: Generation/Consumption (15-min) → Need aggregation to hourly
- **Capacity**: Annual → Forward-fill for daily values

## Priority 1: Critical Net Load Features

### 1. Net Load (Most Important)
```python
# Primary Net Load calculation
Net_Load = Total_Demand - Wind_Offshore - Wind_Onshore - Photovoltaics

# Alternative definitions to test
Residual_Load = grid_load - renewables  # Already in consumption data
Net_Load_Extended = Total_Demand - All_Renewables  # Include hydro, biomass
```

**Engineering Steps**:
1. Aggregate 15-min generation to hourly (sum)
2. Aggregate 15-min consumption to hourly (sum)
3. Calculate Net Load = Demand - (Wind_offshore + Wind_onshore + Photovoltaics)
4. Add statistical features: rolling mean, std, min, max over 24h, 168h windows

### 2. Renewable Penetration Metrics
```python
# Core penetration rates
RE_Share = (Wind_offshore + Wind_onshore + Photovoltaics) / Total_Generation
Wind_Share = (Wind_offshore + Wind_onshore) / Total_Generation
Solar_Share = Photovoltaics / Total_Generation

# Capacity utilization rates
Wind_Utilization = Wind_Generation / Wind_Installed_Capacity
Solar_Utilization = Solar_Generation / Solar_Installed_Capacity
```

## Priority 2: Marginal Plant Indicators

### 3. Generation Mix Features
```python
# Must-run generation (inflexible)
Must_Run = Nuclear + Lignite + Biomass  # Nuclear = 0 after 2023

# Flexible generation (price-setting)
Flexible_Gen = Fossil_gas + Hard_coal + Hydro_pumped_storage

# Marginal plant proxy
Gas_Share = Fossil_gas / Total_Generation  # Gas often marginal
Coal_Share = Hard_coal / Total_Generation

# Capacity factors (utilization rates)
Gas_Capacity_Factor = Fossil_gas / Gas_Installed_Capacity
```

## Priority 3: German Market Dynamics

### 4. Industrial Activity Proxies
```python
# Industrial load patterns (45% of German consumption)
Industrial_Proxy = Total_Demand - Residential_Baseline
Weekday_Load_Factor = Current_Load / Weekly_Average_Load

# Industrial scheduling effects
Is_Weekday = (day_of_week < 5).astype(int)
Is_Holiday = check_german_holidays(date)  # German holiday calendar
Is_Bridge_Day = detect_bridge_days(date)  # German bridge day patterns
```

### 5. Temporal Features (German-specific)
```python
# Time-based features
hour = datetime.hour
day_of_week = datetime.dayofweek
month = datetime.month
is_weekend = (day_of_week >= 5).astype(int)

# German-specific seasonality
is_winter = month.isin([12, 1, 2]).astype(int)  # Low solar season
is_summer = month.isin([6, 7, 8]).astype(int)   # High solar season

# Cyclical encoding
hour_sin = np.sin(2 * np.pi * hour / 24)
hour_cos = np.cos(2 * np.pi * hour / 24)
day_sin = np.sin(2 * np.pi * day_of_week / 7)
day_cos = np.cos(2 * np.pi * day_of_week / 7)
month_sin = np.sin(2 * np.pi * month / 12)
month_cos = np.cos(2 * np.pi * month / 12)
```

## Priority 4: Volatility and Risk Features

### 6. Renewable Forecast Error Proxies
```python
# Renewable volatility (proxy for forecast errors)
Wind_Volatility = Wind_Generation.rolling(24).std()
Solar_Volatility = Solar_Generation.rolling(24).std()
RE_Combined_Vol = (Wind_Generation + Solar_Generation).rolling(24).std()

# Sudden changes (forecast errors)
Wind_Hourly_Change = Wind_Generation.diff(1)
Solar_Hourly_Change = Solar_Generation.diff(1)
Net_Load_Change = Net_Load.diff(1)
```

### 7. System Stress Indicators
```python
# Capacity margins and system stress
Total_Available_Capacity = sum(all_installed_capacities)  # Annual data
Capacity_Margin = Total_Available_Capacity - Peak_Demand
Load_Factor = Current_Demand / Peak_Demand_Historical

# Scarcity indicators
High_Demand_Indicator = (Current_Demand > quantile_90_demand).astype(int)
Low_RE_Indicator = (RE_Share < quantile_25_re_share).astype(int)
```

## Priority 5: Cross-Border Integration

### 8. Neighboring Market Features
```python
# Price differences (arbitrage opportunities)
Price_Diff_France = DE_Price - France_Price
Price_Diff_Netherlands = DE_Price - Netherlands_Price
Price_Diff_Austria = DE_Price - Austria_Price

# Average neighbor price
Avg_Neighbor_Price = mean([Belgium, Denmark1, France, Netherlands, Austria])
Price_Premium_to_Neighbors = DE_Price - Avg_Neighbor_Price

# Interconnector utilization proxy
Cross_Border_Spread = std([neighboring_country_prices])
```

## Priority 6: Lagged and Historical Features

### 9. Price Persistence and Momentum
```python
# Autoregressive features
Price_lag_1h = Price.shift(1)
Price_lag_24h = Price.shift(24)  # Same hour yesterday
Price_lag_168h = Price.shift(168)  # Same hour last week

# Moving averages
Price_MA_24h = Price.rolling(24).mean()
Price_MA_168h = Price.rolling(168).mean()

# Price momentum
Price_Change_1h = Price.diff(1)
Price_Change_24h = Price.diff(24)
```

### 10. Historical Context Features
```python
# Rolling statistics for context
Demand_MA_24h = Total_Demand.rolling(24).mean()
Demand_Std_24h = Total_Demand.rolling(24).std()
Demand_Zscore = (Total_Demand - Demand_MA_24h) / Demand_Std_24h

# Seasonal adjustments
Demand_Seasonal_Norm = Total_Demand / seasonal_average_demand[month, hour]
RE_Seasonal_Norm = RE_Generation / seasonal_average_re[month, hour]
```

## Implementation Roadmap

### Phase 1: Core Features (Week 1)
1. **Net Load calculation** (Priority 1)
2. **Basic temporal features** (hour, day, month)
3. **Renewable shares** and penetration rates
4. **Price lags** (1h, 24h, 168h)

### Phase 2: German Market Features (Week 2)
1. **Industrial activity proxies** (weekday/weekend patterns)
2. **Generation mix features** (gas share, capacity factors)
3. **German holiday effects**
4. **Seasonal adjustments**

### Phase 3: Advanced Features (Week 3)
1. **Volatility measures** (renewable volatility, price volatility)
2. **System stress indicators** (capacity margins, load factors)
3. **Cross-border arbitrage** features
4. **Non-linear transformations** and interactions

### Phase 4: Feature Selection & Validation (Week 4)
1. **Correlation analysis** with target prices
2. **Feature importance** ranking via model training
3. **Stability testing** across different time periods
4. **Final feature set** optimization

## Data Engineering Considerations

### Time Alignment Strategy
```python
# 15-min to hourly aggregation
def aggregate_to_hourly(df_15min):
    return df_15min.resample('H').agg({
        'generation_columns': 'sum',    # Energy values (MWh)
        'price_columns': 'mean',        # Intensive properties
        'capacity_columns': 'first'     # Time-invariant within hour
    })
```

### Missing Data Handling
- **Linear interpolation** for short gaps (<2 hours)
- **Forward fill** for capacity data (annual to daily)
- **Seasonal interpolation** for longer gaps using historical patterns
- **Quality flags** to track interpolated vs. actual data

### Feature Scaling Strategy
- **RobustScaler** for main features (handles price spikes)
- **StandardScaler** for normally distributed temporal features
- **MinMaxScaler** for bounded ratios and shares (0-1 range)
- **Log transformation** for highly skewed variables (prices during extreme events)

This strategy prioritizes the most causally important features while leveraging the rich German market data available.