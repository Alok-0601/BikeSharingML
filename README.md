# Bike Sharing Demand Prediction

## Project Overview

Predicting how many bikes will be rented at any given hour sounds simple on the surface — but the demand is shaped by a surprisingly complex mix of time, weather, and human behavior. A Tuesday morning rush hour looks nothing like a Sunday afternoon, and a rainy day completely changes the picture regardless of the time. This project tackles that complexity using ensemble learning on the Kaggle Bike Sharing Demand dataset.

The task is a regression problem: given historical data on weather conditions, time, and rider type, predict the total hourly bike rental count. What makes this interesting is that casual riders and registered commuters behave very differently, so rather than predicting total count directly, the models predict casual and registered rentals separately and combine them — a classic target decomposition strategy that significantly improves accuracy.


## Dataset

The dataset comes from the Kaggle Bike Sharing Demand competition and contains hourly rental records along with features like temperature, humidity, windspeed, season, and whether the day is a holiday or working day.

The target variable count is the total number of rentals per hour, broken down into:
--> casual — non-registered, spontaneous riders
-->registered — regular commuters with memberships

## Feature Engineering

Raw features alone weren't enough. Several new features were engineered to capture the behavioral patterns in the data:

--> Datetime decomposition — extracted year, month, hour, and day of week from the timestamp, since rental patterns are heavily time-dependent
-->Commuter vs. casual rider flags — created binary features (hour_workingday_casual and hour_workingday_registered) that encode peak usage windows for each rider type. Registered commuters spike at 8am and 5-6pm on working days; casual riders are active between 10am and 7pm regardless of the day
-> Year-season combination— combined year and season into a single year_season feature to capture the overall growth trend in rentals across time
-->Seasonal median count — computed the median rental count per year_season group and joined it back as a feature (count_season), giving the model a sense of baseline demand for each period
-->Log transformation — applied log(x + 1) to the target variables to normalize their right-skewed distributions before training



## Models

Two ensemble regressors were trained and compared:

Gradient Boosting Regressor (GBDT)
- Builds trees sequentially, each correcting the residual errors of the previous one
- Tuned using GridSearchCV with StratifiedKFold cross-validation

**Random Forest Regressor**
- Builds trees in parallel using bootstrap sampling and feature randomization
- Same tuning approach as GBDT


Both models were trained separately on casual_log and registered_log, with predictions exponentiated back and clipped at zero before summing.





Giving more weight to the better-performing GBDT model produced the best result — a sensible outcome since weighted ensembles work best when models have meaningfully different error profiles rather than just different magnitudes.

The evaluation metric throughout was RMSLE (Root Mean Squared Logarithmic Error), which penalizes underestimates more than overestimates — appropriate for demand forecasting where falling short of supply is more costly than overshooting.



## Conclusion

This project demonstrates how target decomposition, careful feature engineering, and model ensembling can push performance well beyond a naive baseline. The key insight was treating casual and registered riders as fundamentally different populations rather than lumping them together — their demand curves respond to completely different signals. The final weighted ensemble placed in the **top 1% of the Kaggle leaderboard**, validating that approach.


