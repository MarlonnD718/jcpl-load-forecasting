"""Train and evaluate a decision tree regressor per out-of-sample horizon."""

import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

from . import config
from . import data_loaders as dl

WEATHER_COLS = ["temp_f", "dew_point_f", "humidity"]

MODEL_NAMES = ("tree", "forest", "forest_tuned", "gbm")


def make_model(name: str = "tree"):
    """Build an untrained model. 'tree' is the original baseline."""
    if name == "tree":
        return DecisionTreeRegressor(max_depth=8, min_samples_leaf=20, random_state=42)
    if name == "forest":
        return RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=10,
                                     n_jobs=-1, random_state=42)
    if name == "forest_tuned":
        # Tuned for the no-look-ahead (typical weather) case on 4 validation windows that all
        # come before the final test window (see docs/changes report). max_features=0.5 is the
        # main change: each split sees half the features, so the model leans less on weather.
        return RandomForestRegressor(n_estimators=200, max_depth=10, min_samples_leaf=10,
                                     max_features=0.5, n_jobs=-1, random_state=42)
    if name == "gbm":
        return HistGradientBoostingRegressor(max_depth=6, learning_rate=0.08, max_iter=300,
                                             random_state=42)
    raise ValueError(f"Unknown model '{name}'. Choose from {MODEL_NAMES}")


def wape(y_true, y_pred) -> float:
    """Weighted absolute percentage error: total absolute error / total actual load."""
    y_true = np.asarray(y_true)
    return float(np.abs(y_true - np.asarray(y_pred)).sum() / np.abs(y_true).sum())


def use_forecast_weather(test: pd.DataFrame) -> pd.DataFrame:
    """Replace the test weather with archived day-ahead forecasts (no look-ahead)."""
    fc = dl.load_forecast_weather()
    out = test.copy()
    aligned = fc.reindex(out.index)
    missing = aligned[WEATHER_COLS].isna().any(axis=1)
    if missing.all():
        raise ValueError("Forecast file has no hours in the test window - refetch with a later end date.")
    if missing.any():
        print(f"[use_forecast_weather] {missing.sum()}/{len(out)} test hours have no forecast; "
              "keeping observed weather for those hours")
        aligned = aligned.fillna(out[WEATHER_COLS])
    out[WEATHER_COLS] = aligned[WEATHER_COLS].to_numpy()
    return out


def use_typical_weather(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Replace the test weather with the training average for the same month and hour.

    Stand-in for a real weather forecast: observed weather is not known in
    advance, so this shows how much accuracy depends on knowing it.
    """
    typical = train.groupby([train.index.month, train.index.hour])[WEATHER_COLS].mean()
    keys = pd.MultiIndex.from_arrays([test.index.month, test.index.hour])
    out = test.copy()
    out[WEATHER_COLS] = typical.reindex(keys).to_numpy()
    return out.fillna(train[WEATHER_COLS].mean())


def evaluate_horizons(df: pd.DataFrame, feature_cols: list[str], target_col: str = "load_mw",
                       horizons_days: tuple = config.HORIZONS_DAYS, model_name: str = "tree",
                       weather: str = "observed", verbose: bool = True) -> dict:
    """Chronological train/test split at each horizon; trains a fresh model per horizon.

    model_name: 'tree' (default, original baseline), 'forest' or 'gbm'.
    weather: 'observed' uses the weather that actually happened in the test window;
             'typical' swaps in month/hour average weather (no look-ahead);
             'forecast' swaps in archived day-ahead forecasts (no look-ahead, realistic);
             'none' drops the weather features entirely (calendar + hour only).
    Models are otherwise trained on observed weather.

    Returns {horizon_days: {"model", "mae", "rmse", "mape", "wape", "importances",
                            "n_test_rows", "y_true", "y_pred"}}
    """
    results = {}
    last_date = df.index.max()
    if weather == "none":
        feature_cols = [c for c in feature_cols if c not in WEATHER_COLS]

    for h in horizons_days:
        cutoff = last_date - pd.Timedelta(days=h)
        train = df.loc[df.index <= cutoff]
        test = df.loc[(df.index > cutoff) & (df.index <= last_date)]

        if train.empty or test.empty:
            if verbose: print(f"[evaluate_horizons] skipping {h}-day horizon - not enough data")
            continue

        if weather == "typical":
            test = use_typical_weather(train, test)
        elif weather == "forecast":
            test = use_forecast_weather(test)

        model = make_model(model_name)
        model.fit(train[feature_cols], train[target_col])
        preds = model.predict(test[feature_cols])

        mae = mean_absolute_error(test[target_col], preds)
        rmse = mean_squared_error(test[target_col], preds) ** 0.5
        mape = mean_absolute_percentage_error(test[target_col], preds)
        if hasattr(model, "feature_importances_"):
            importances = pd.Series(model.feature_importances_, index=feature_cols)
        else:  # HistGradientBoosting has no built-in importances - use permutation importance
            from sklearn.inspection import permutation_importance
            sample = test.iloc[:: max(1, len(test) // 500)]
            pi = permutation_importance(model, sample[feature_cols], sample[target_col],
                                        n_repeats=3, random_state=42)
            imp = np.clip(pi.importances_mean, 0, None)
            importances = pd.Series(imp / imp.sum() if imp.sum() else imp, index=feature_cols)
        importances = importances.sort_values(ascending=False)

        results[h] = {
            "model": model, "mae": mae, "rmse": rmse, "mape": mape,
            "wape": wape(test[target_col], preds),
            "importances": importances, "n_test_rows": len(test),
            "y_true": test[target_col], "y_pred": pd.Series(preds, index=test.index),
        }

        if verbose:
            print(f"\n[{h}-day horizon] train={len(train)} test={len(test)}")
            print(f"  MAE={mae:.2f} MW | RMSE={rmse:.2f} MW | MAPE={mape:.4f}")
            print(f"  Top features: {importances.head(5).to_dict()}")

    return results


def save_pickle(obj, rate_class: str, name: str, out_dir=config.MODELS_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{rate_class}_{name}.pkl"
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    print(f"[save_pickle] saved {path}")
    return path
