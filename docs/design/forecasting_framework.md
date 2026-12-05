# Forecasting framework conception. 


We currently have the following dataset available (which will be extended in the future). 

Our main task is to forecast the price. We focus on the day ahead market for now and only produce hourly forecasts. 
You are absolutely right. That's an excellent and precise observation that gets to the heart of a practical implementation detail.


## Forecasting setting
My apologies for the shorthand. You have correctly identified that if you run the forecast at 10:00 AM, the model's output must be longer than just the 24 or 36 hours of the delivery period.

Let's clarify with the correct terminology and timing.

Model Output Horizon vs. Bidding Horizon

When we discuss this, we need to separate two concepts:

    The Bidding Horizon: This is the period you are actually placing bids for. For the day-ahead market, this is the 24 hours of the next day (e.g., all of Tuesday from 00:00 to 24:00).

    The Model's Forecast Horizon: This is the total length of the prediction your model needs to generate, starting from the moment you run it.

You are correct that the Model's Forecast Horizon must be longer to cover the "gap" between when you run the forecast and when the bidding period begins.

Putting it into a Timeline

Let's use your example. You are building your bids on Monday morning for the delivery day of Tuesday.

    10:00 AM Monday: You run your forecast model.

    The "Lead Time": There are 14 hours remaining on Monday (from 10:00 to 24:00). Your model must predict these hours.

    The Bidding Horizon: The full 24 hours of Tuesday (from 00:00 to 24:00).

    The Strategic Look-Ahead: The recommended first 12 hours of Wednesday (from 00:00 to 12:00) to inform your end-of-day strategy for Tuesday.

Therefore, the total length of the forecast your model needs to produce is:

14 hours (rest of Monday) + 24 hours (all of Tuesday) + 12 hours (part of Wednesday) = 50 hours

So, your initial task should be framed more precisely:

    At 10:00 AM, run a forecast with a total horizon of at least 50 hours.

From this 50-hour output, you will primarily use the segment covering Tuesday 00:00 to Wednesday 12:00 to create your bids.


## Evaluation metrics

### Basics
For the evaluation metrics we want to consider standard metrics: 
- WAPE
- bias 
- MAD mean absolute deviation

### Advanced
but also more specific metrics that capture the dynamics of the problem better which should capture the timing of lows and highs in prices very well as this is the key criterium. We want to buy low and sell high, so we care most about those metrics. Think how we can develop such metrics

### Probabilistic
Further we want to add probabilistic metrics such as the calibration, the Continous ranked probability score and the energy score. Further we need to find a way to create samples from the probabilistic forecasts for sample based metrics. 

## Forecasting methods
We want to start with simple but proven baselines, instead of trying all possible models we should focus on the proven and critical ones first. 

Lets focus on simple baselines first (use nixtla): 
- MSTL with multiple seasonalities (daily, weekly)
- seasonal naive
- sarimax with daily and weekly seasonalities with and without covariates (focus on the most important covariates first)

Then lets consider XGBoost (use nixlta mlforecast)
- (focus on the most important covariates first) using quantile functions direclty 


## High level design

Now your task is to create a high level design satisfying the requirements. 
Its critical to derive a good representation of the forecast that allows the evaluation, but also also consumption in the optimization model: src/energy_trading/optimization/vectorized_optimizer.py. 
We might have to update the ForecastOutput object which is consumed as a list of ForecastOutputs. One ForecastOutput can be thought of as one scenario / forecasted trajectory. 

Further we then have to think of a way how we can compare the outputs of forecasting models and the actuals. Its important to only focus the evaluation on the relevant timeframe (i.e. the critical 24 (whole next day) and 36 (whole next day + 12 hours till the next bidding) hours, we should report all metrics w.r.t. those (but should be configurable) timeframes. 

After thinking how we do the evaluation and we do the outputs lets think how we build the models. While initially we do always use the nixtla models, we should design the framework agnostic of the underlying forecasting model. At a later point we want to test bayesian VAR and causal models so we need to be flexible. Still a good starting point for the output format can be the nixtla output format. 

Lastly we have to think about how we can design a plotting framework that shows us how our approaches performed. It must be flexible and extensible. 


Furthermore, we have to think about how we organize and run the experiments for the different tasks, How we test and compare our models.


https://nixtlaverse.nixtla.io/statsforecast/index.html
https://nixtlaverse.nixtla.io/mlforecast/index.html
https://nixtlaverse.nixtla.io/hierarchicalforecast/index.html



