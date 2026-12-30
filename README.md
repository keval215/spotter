# Freight rate prediction

Estimate posted load prices in USD for November and December 2025. The submitted file is validation_predictions.csv. The fixed scenario chart is in scorer_results/candidate_december.png.

## Reproduce

Use Python 3.13 and the original Spotter files. Put train_test.csv, validation.csv, validation_predictions_template.csv and december_chart_inputs.csv in data/. Replace hyphens in downloaded CSV filenames with underscores. The December file can be blank in the prediction column or already filled.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe solution.py
.venv/Scripts/python.exe score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

On macOS or Linux use .venv/bin/python for the environment interpreter. Run from the project root. The solution regenerates backtest.csv, prints the city holdout metrics, writes validation_predictions.csv in template order and fills the December CSV in place. The supplied scorer validates both outputs and regenerates the chart. Spotter computes the final metrics.

## Approach

The baseline uses median dollars per mile by equipment. Each expanding window predicts the next two months. The core CatBoost model learns log rate per mile using shipment, geography and date features. The market and quote experiments each add one field to the core. The market variant achieved the lowest mean window MAE. See Spotter_Report.pdf for results, sensitivity to unseen cities, exclusions and scenario assumptions.

In backtest.csv, MAE, RMSE, median absolute error and mean signed error (prediction less actual) are in dollars. MAPE is a percentage. The three windows were used for model selection. The final targets are unavailable.
