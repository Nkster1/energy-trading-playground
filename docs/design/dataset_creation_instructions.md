# Dataset creation instructions

We have to create the forecasting dataset.
1. understand in depth the Entsoe API schema, understand and summarize all the available data
2. understand in depth the potential features outlined in docs/design/feature_engineering_strategy.md
3. match the available data with the potential features, for each mentioned data source work out which query to use to obtain the required information
4. think about the format of the final feature frame, what columns will we add, what is the index
5. think how to implement the feature frame construction in a solid way, write a clean well documented python snippet that constructs the final dataframe


## Entsoe api
 For that we have access to the entso python pandas api which is documented in the following file: src/energy_trading/data/entsoe_api/api_schema.json. 

Here you can see an example of how to use the api: 
```
from entsoe import EntsoePandasClient
import pandas as pd

client = EntsoePandasClient(api_key=<YOUR API KEY>)

start = pd.Timestamp('20171201', tz='Europe/Brussels')
end = pd.Timestamp('20180101', tz='Europe/Brussels')
country_code = 'BE'  # Belgium
country_code_from = 'FR'  # France
country_code_to = 'DE_LU' # Germany-Luxembourg
type_marketagreement_type = 'A01'
contract_marketagreement_type = "A01"
process_type = 'A51'

# methods that return Pandas Series
df = client.query_day_ahead_prices(country_code, start=start, end=end)
```