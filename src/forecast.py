from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


CASE_FEATURES = [
    "log_cases_current",
    "log_cases_lag_1",
    "log_cases_lag_2",
    "log_cases_lag_4",
    "log_cases_mean_4",
    "growth_1",
    "growth_2",
    "growth_4",
]
MOBILITY_FEATURES = [
    "retail_mobility_lag_1",
    "workplace_mobility_lag_1",
    "residential_mobility_lag_1",
]
NUMERIC_FEATURES = CASE_FEATURES + MOBILITY_FEATURES + [
    "target_week_sin",
    "target_week_cos",
    "log_population",
]
CASE_ONLY_FEATURES = [feature for feature in NUMERIC_FEATURES if feature not in MOBILITY_FEATURES]
PREDICTION_COLUMNS = [
    "persistence", "four_week_mean", "case_only_boost", "mobility_boost"
]


def build_model_table(panel: pd.DataFrame) -> pd.DataFrame:
    frame = panel.copy().sort_values(["state", "date"])
    grouped = frame.groupby("state", sort=False)

    frame["log_cases_current"] = np.log1p(frame["cases"])
    for lag in (1, 2, 4):
        frame[f"log_cases_lag_{lag}"] = np.log1p(grouped["cases"].shift(lag))
    case_mean = grouped["cases"].transform(lambda values: values.rolling(4, min_periods=4).mean())
    frame["log_cases_mean_4"] = np.log1p(case_mean)
    for lag in (1, 2, 4):
        frame[f"growth_{lag}"] = frame["log_cases_current"] - frame[f"log_cases_lag_{lag}"]

    for column in ("retail_mobility", "workplace_mobility", "residential_mobility"):
        frame[f"{column}_lag_1"] = grouped[column].shift(1)

    frame["target_cases"] = grouped["cases"].shift(-1)
    frame["target_week"] = frame["date"] + pd.Timedelta(days=7)
    week_number = frame["target_week"].dt.isocalendar().week.astype(float)
    frame["target_week_sin"] = np.sin(2 * np.pi * week_number / 52.18)
    frame["target_week_cos"] = np.cos(2 * np.pi * week_number / 52.18)
    frame["log_population"] = np.log(frame["population_2011"])
    frame["persistence"] = frame["cases"]
    frame["four_week_mean"] = case_mean

    # Four weeks of history are required; the final target stays empty for forecasting.
    return frame.dropna(subset=["log_cases_lag_4", "log_cases_mean_4"]).reset_index(drop=True)


def _make_model(numeric_features: list[str]) -> Pipeline:
    preprocessor = ColumnTransformer(
        [
            ("state", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["state"]),
            ("numeric", SimpleImputer(strategy="median"), numeric_features),
        ]
    )
    regressor = HistGradientBoostingRegressor(
        learning_rate=0.05,
        max_iter=180,
        max_leaf_nodes=12,
        min_samples_leaf=25,
        l2_regularization=2.0,
        random_state=42,
    )
    return Pipeline([("prepare", preprocessor), ("model", regressor)])


def _fit_growth_model(train: pd.DataFrame, numeric_features: list[str]) -> Pipeline:
    model = _make_model(numeric_features)
    features = ["state", *numeric_features]
    growth = np.log1p(train["target_cases"]) - np.log1p(train["persistence"])
    model.fit(train[features], growth.clip(-2.5, 2.5))
    return model


def _predict_growth(
    model: Pipeline, frame: pd.DataFrame, numeric_features: list[str]
) -> np.ndarray:
    features = ["state", *numeric_features]
    growth = np.clip(model.predict(frame[features]), -1.5, 1.5)
    return np.clip(np.expm1(np.log1p(frame["persistence"].to_numpy()) + growth), 0, None)


def _select_blend_weight(train: pd.DataFrame, numeric_features: list[str]) -> float:
    """Choose how far to move from persistence using only the last 8 training weeks."""
    validation_start = train["target_week"].max() - pd.Timedelta(weeks=7)
    inner_train = train[train["target_week"] < validation_start]
    validation = train[train["target_week"] >= validation_start]
    model = _fit_growth_model(inner_train, numeric_features)
    raw_prediction = _predict_growth(model, validation, numeric_features)

    scores = {}
    for weight in (0.0, 0.25, 0.5, 0.75, 1.0):
        blended = (1 - weight) * validation["persistence"] + weight * raw_prediction
        scores[weight] = score_predictions(validation["target_cases"], blended)["wape_pct"]
    return min(scores, key=scores.get)


def score_predictions(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    actual_values = actual.to_numpy(dtype=float)
    predicted_values = np.clip(predicted.to_numpy(dtype=float), 0, None)
    error = predicted_values - actual_values
    denominator = actual_values.sum()
    return {
        "mae": float(np.mean(np.abs(error))),
        "wape_pct": float(100 * np.abs(error).sum() / denominator),
        "rmsle": float(np.sqrt(np.mean((np.log1p(predicted_values) - np.log1p(actual_values)) ** 2))),
        "bias_pct": float(100 * error.sum() / denominator),
    }


def run_backtest(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dated = table.dropna(subset=["target_cases"]).copy()
    fold_starts = pd.to_datetime(
        ["2021-03-28", "2021-04-25", "2021-05-23", "2021-06-20", "2021-07-18"]
    )
    predictions = []

    for fold, start in enumerate(fold_starts, 1):
        end = start + pd.Timedelta(weeks=3)
        train = dated[dated["target_week"] < start]
        test = dated[dated["target_week"].between(start, end)].copy()
        if test["target_week"].nunique() != 4:
            raise ValueError(f"Fold {fold} does not contain four complete weeks")

        case_weight = _select_blend_weight(train, CASE_ONLY_FEATURES)
        case_model = _fit_growth_model(train, CASE_ONLY_FEATURES)
        case_prediction = _predict_growth(case_model, test, CASE_ONLY_FEATURES)
        test["case_only_boost"] = (
            (1 - case_weight) * test["persistence"] + case_weight * case_prediction
        )

        weight = _select_blend_weight(train, NUMERIC_FEATURES)
        model = _fit_growth_model(train, NUMERIC_FEATURES)
        raw_prediction = _predict_growth(model, test, NUMERIC_FEATURES)
        test["mobility_boost"] = (1 - weight) * test["persistence"] + weight * raw_prediction
        test["fold"] = fold
        test["blend_weight"] = weight
        predictions.append(
            test[[
                "fold", "blend_weight", "state", "state_name", "target_week", "population_2011",
                "target_cases", *PREDICTION_COLUMNS,
            ]]
        )

    predictions = pd.concat(predictions, ignore_index=True)
    summary = pd.DataFrame(
        [{"model": model, **score_predictions(predictions["target_cases"], predictions[model])}
         for model in PREDICTION_COLUMNS]
    )
    fold_metrics = pd.DataFrame(
        [
            {"fold": fold, "model": model, **score_predictions(group["target_cases"], group[model])}
            for fold, group in predictions.groupby("fold")
            for model in PREDICTION_COLUMNS
        ]
    )
    state_metrics = pd.DataFrame(
        [
            {
                "state": state,
                "state_name": group["state_name"].iloc[0],
                "model": model,
                "actual_cases": group["target_cases"].sum(),
                **score_predictions(group["target_cases"], group[model]),
            }
            for state, group in predictions.groupby("state")
            for model in PREDICTION_COLUMNS
        ]
    )
    return predictions, summary, fold_metrics, state_metrics


def forecast_next_week(table: pd.DataFrame) -> pd.DataFrame:
    train = table.dropna(subset=["target_cases"])
    latest = table.loc[table.groupby("state")["date"].idxmax()].copy()
    weight = _select_blend_weight(train, NUMERIC_FEATURES)
    model = _fit_growth_model(train, NUMERIC_FEATURES)
    raw_prediction = _predict_growth(model, latest, NUMERIC_FEATURES)
    latest["predicted_cases"] = (1 - weight) * latest["persistence"] + weight * raw_prediction
    latest["predicted_cases_per_100k"] = 100_000 * latest["predicted_cases"] / latest["population_2011"]
    latest["blend_weight"] = weight
    return latest[[
        "state", "state_name", "target_week", "blend_weight",
        "predicted_cases", "predicted_cases_per_100k"
    ]].sort_values("predicted_cases", ascending=False)
