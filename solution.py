from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

DATA = Path("data")
CATEGORICAL = ["pickup", "delivery", "equipment"]
COORDINATES = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]


def read_loads(filename):
    return pd.read_csv(DATA / filename, parse_dates=["date"])


def features(loads, weight_medians, signal):
    x = loads[CATEGORICAL + ["distance"] + COORDINATES].copy()
    x["east"] = loads.delivery_lon - loads.pickup_lon
    x["north"] = loads.delivery_lat - loads.pickup_lat
    weights = loads.weight.where(loads.weight > 0)
    x["weight"] = weights.fillna(loads.equipment.map(weight_medians))
    x["weekday"] = loads.date.dt.dayofweek
    x["day"] = loads.date.dt.dayofyear
    if signal:
        x[signal] = loads[signal]
    return x


def predict(train, future, signal):
    rate_per_mile = train.posted_rate / train.distance
    fit = train.loc[rate_per_mile.between(1, 4)]
    weight_medians = fit.loc[fit.weight > 0].groupby("equipment").weight.median()

    model = CatBoostRegressor(
        iterations=320,
        depth=6,
        learning_rate=0.12,
        one_hot_max_size=80,
        loss_function="RMSE",
        cat_features=CATEGORICAL,
        random_seed=42,
        thread_count=3,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(features(fit, weight_medians, signal), np.log(rate_per_mile.loc[fit.index]))
    log_rates = model.predict(features(future, weight_medians, signal), thread_count=3)
    return future.distance.to_numpy() * np.exp(log_rates)


def metrics(actual, prediction):
    error = prediction - actual
    return {
        "mae": abs(error).mean(),
        "rmse": np.sqrt(np.mean(error**2)),
        "median": np.median(abs(error)),
        "mape": np.mean(abs(error) / actual) * 100,
        "bias": error.mean(),
    }


def backtest(train):
    records = []
    for month in (5, 7, 9):
        start = pd.Timestamp(2025, month, 1)
        end = start + pd.DateOffset(months=2)
        history = train.loc[train.date < start]
        test = train.loc[(train.date >= start) & (train.date < end)]

        rates = history.posted_rate / history.distance
        typical = rates.groupby(history.equipment).median()
        predictions = {
            "baseline": test.distance * test.equipment.map(typical),
            "core": predict(history, test, None),
            "market": predict(history, test, "market_index"),
            "quote": predict(history, test, "quote_signal"),
        }
        for name, prediction in predictions.items():
            scores = metrics(test.posted_rate, prediction)
            print(f"{start.date()} {name} MAE ${scores['mae']:.2f}")
            records.append({
                "start": start.date(),
                "train": len(history),
                "test": len(test),
                "model": name,
                **scores,
            })
    pd.DataFrame(records).to_csv("backtest.csv", index=False)


def cold_start(train):
    unseen = sorted(train.pickup.unique())[::8]
    held_out = train.pickup.isin(unseen) | train.delivery.isin(unseen)
    past = train.date < "2025-09-01"
    test = train.loc[~past & held_out]
    prediction = predict(train.loc[past & ~held_out], test, "market_index")
    scores = metrics(test.posted_rate, prediction)
    print(f"Held-out cities ({len(test)} loads): {', '.join(unseen)}")
    print({name: round(float(value), 2) for name, value in scores.items()})


def december_features(chart, train):
    scenario = chart.copy()
    for column in COORDINATES:
        city, _ = column.split("_")
        scenario[column] = chart[city].map(train.groupby(city)[column].median())

    cutoff = train.date.max() - pd.DateOffset(days=30)
    scenario["market_index"] = train.loc[train.date > cutoff, "market_index"].median()
    return scenario


def generate(train):
    loads = read_loads("validation.csv")
    chart = read_loads("december_chart_inputs.csv")
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    if not loads.load_id.is_unique or not template.load_id.is_unique:
        raise ValueError("Duplicate load IDs")
    if set(template.load_id) != set(loads.load_id):
        raise ValueError("Template and validation loads differ")

    future = pd.concat([loads, december_features(chart, train)], ignore_index=True)
    rates = predict(train, future, "market_index").round(2)
    lookup = pd.Series(rates[:len(loads)], index=loads.load_id)
    template["predicted_rate"] = template.load_id.map(lookup)
    chart["predicted_rate"] = rates[len(loads):]
    template.to_csv("validation_predictions.csv", index=False)
    chart.to_csv(DATA / "december_chart_inputs.csv", index=False)


if __name__ == "__main__":
    training = read_loads("train_test.csv")
    backtest(training)
    cold_start(training)
    generate(training)
