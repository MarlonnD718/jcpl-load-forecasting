"""Rolling-origin month-ahead backtest (responds to the Week 9 feedback).

For every forecast month (default: the 12 months June 2023 - May 2024, the same for every
rate class), each method is trained only on data before that month and then predicts all
hours of the month. Weather in the test month is unknown at the forecast origin, so it is
replaced by one of:
  scenarios   - run the model once with each past year's weather for the same calendar
                dates, then average the predictions (GEFCom2014-style temperature scenarios)
  climatology - training-period average weather for each month and hour (Week 9 method)
  observed    - the weather that actually happened (diagnostic only, not a real forecast)

Methods
  base_longrun   weekday/hour mean over all training data (Week 9 baseline)
  base_recent4w  weekday/hour mean over the 4 weeks before the origin   (feedback point 1)
  base_recent8w  weekday/hour mean over the 8 weeks before the origin   (feedback point 1)
  vanilla        Tao Hong's vanilla multiple linear regression benchmark
  gbm            gradient boosted trees on a chosen feature set           (feedback point 2)
  gbm_peak       gbm with a peak-weighted loss                             (feedback point 3)
  gbm_upper      gbm, 90th percentile across weather scenarios instead of the mean (peak planning)
  gbm_level      gbm that predicts load relative to the 4 weeks before the origin (handles level
                 shifts), with _peak and _upper variants                   (recommended model)
  lstm, lstm_peak  see src/lstm_model.py (needs PyTorch)

Metrics per class and month: WAPE, MAE, and on the top 10% of actual hours in the month:
peak MAE, peak WAPE and peak bias (mean forecast - actual; negative = under-forecast).

Usage
  python -m src.backtest --classes Res GTI --sets wx_cal wx_cal_cust
  python -m src.backtest --all                      # everything, all 11 classes
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from . import config
from . import data_loaders as dl
from . import extra_features as ef

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
ORIGINS = pd.date_range("2023-06-01", "2024-05-01", freq="MS")

WEATHER = ["temp_f", "dew_point_f", "humidity", "temp_24h_mean"]
CALENDAR = ["hour", "dow", "month", "holiday", "doy"]
GROUPS = {"cust": ef.CUSTOMER_COLS, "econ": ef.ECONOMIC_COLS, "gen": ef.GENERATION_COLS}

# Feature sets for the ablation: weather + calendar first, then one group at a time
FEATURE_SETS = {
    "cal": CALENDAR,
    "wx_cal": WEATHER + CALENDAR,
    "wx_cal_cust": WEATHER + CALENDAR + GROUPS["cust"],
    "wx_cal_econ": WEATHER + CALENDAR + GROUPS["econ"],
    "wx_cal_gen": WEATHER + CALENDAR + GROUPS["gen"],
    "wx_cal_all": WEATHER + CALENDAR + GROUPS["cust"] + GROUPS["econ"] + GROUPS["gen"],
}
PEAK_Q = 0.90        # training hours above this quantile count as peak hours
PEAK_WEIGHT = 4.0    # peak hours count this many times more in the loss


# ---------------------------------------------------------------- data

def add_derived_weather(wx: pd.DataFrame) -> pd.DataFrame:
    wx = wx.copy()
    # Recency effect: buildings respond to the last day of temperature, not just this hour
    wx["temp_24h_mean"] = wx["temp_f"].rolling(24, min_periods=1).mean()
    return wx


_CACHE = {}


def load_frame(rate_class: str) -> pd.DataFrame:
    """Hourly frame with load, observed weather, calendar and all monthly groups."""
    if rate_class in _CACHE:
        return _CACHE[rate_class]
    y = dl.load_target(rate_class)
    if "wx" not in _CACHE:
        _CACHE["wx"] = dl.load_weather()
    wx = _CACHE["wx"]
    df = y.join(wx, how="inner")
    df = df.loc[~((df.index >= config.COVID_START) & (df.index <= config.COVID_END))]
    df = df.loc[df.index >= "2019-01-01"]
    idx = df.index
    df["hour"], df["dow"], df["month"], df["doy"] = idx.hour, idx.dayofweek, idx.month, idx.dayofyear
    dc = dl.load_date_categories()
    df["holiday"] = dc["Holiday"].reindex(idx.normalize()).fillna(0).to_numpy()
    for g in ("customers", "generation", "economic"):
        df = df.join(ef.load_group(g, idx))
    df = df.dropna(subset=["load_mw"])
    _CACHE[rate_class] = df
    return df


def weather_for_test(test_idx: pd.DatetimeIndex, train_end: pd.Timestamp, mode: str) -> list[pd.DataFrame]:
    """Weather frames to feed the model for the test month (a list: one per scenario)."""
    wx = _CACHE["wx"]
    if mode == "observed":
        return [add_derived_weather(wx).reindex(test_idx)]
    hist = wx.loc[wx.index < train_end]
    if mode == "climatology":
        clim = hist.groupby([hist.index.month, hist.index.hour]).mean()
        vals = clim.reindex(pd.MultiIndex.from_arrays([test_idx.month, test_idx.hour])).to_numpy()
        frame = pd.DataFrame(vals, index=test_idx, columns=wx.columns)
        return [add_derived_weather(frame)]
    if mode == "scenarios":
        frames = []
        for year in sorted(set(hist.index.year)):
            if year >= test_idx[0].year:
                continue
            shifted = test_idx - pd.DateOffset(years=test_idx[0].year - year)
            vals = wx.reindex(shifted)
            if vals["temp_f"].isna().mean() > 0.05:
                continue  # skip years without full weather for these dates
            vals = vals.interpolate(limit_direction="both")
            vals.index = test_idx
            # 24h context before the month uses the real (known) weather before the origin
            ctx = wx.loc[train_end - pd.Timedelta(hours=24): train_end - pd.Timedelta(hours=1)]
            frames.append(add_derived_weather(pd.concat([ctx, vals]))[lambda d: d.index >= test_idx[0]])
        return frames
    raise ValueError(mode)


def split(df: pd.DataFrame, origin: pd.Timestamp):
    end = origin + pd.offsets.MonthBegin(1)
    train = df.loc[df.index < origin].copy()
    test = df.loc[(df.index >= origin) & (df.index < end)].copy()
    train[WEATHER] = add_derived_weather(train[WEATHER[:3]])[WEATHER].to_numpy()
    return train, test


# ---------------------------------------------------------------- methods

def baseline(train, test, weeks=None):
    src = train if weeks is None else train.loc[train.index >= train.index.max() - pd.Timedelta(weeks=weeks)]
    m = src.groupby(["dow", "hour"])["load_mw"].mean()
    return m.reindex(pd.MultiIndex.from_arrays([test["dow"], test["hour"]])).to_numpy()


def vanilla_design(d: pd.DataFrame, t0: pd.Timestamp) -> pd.DataFrame:
    """Hong, Wang & Willis (2011): trend + day*hour + month + month*T^1..3 + hour*T^1..3."""
    T = (d["temp_f"].to_numpy() - 60) / 20
    X = {"trend": ((d.index - t0) / pd.Timedelta(days=365)).to_numpy()}
    dh = pd.get_dummies(d["dow"].astype(str) + "_" + d["hour"].astype(str)).reindex(
        columns=[f"{a}_{b}" for a in range(7) for b in range(24)], fill_value=0)
    mo = pd.get_dummies(d["month"]).reindex(columns=range(1, 13), fill_value=0)
    hr = pd.get_dummies(d["hour"]).reindex(columns=range(24), fill_value=0)
    out = [pd.DataFrame(X, index=d.index), dh.set_axis(d.index), mo.add_prefix("m").set_axis(d.index)]
    for p in (1, 2, 3):
        out.append(mo.mul(T ** p, axis=0).add_prefix(f"mT{p}_").set_axis(d.index))
        out.append(hr.mul(T ** p, axis=0).add_prefix(f"hT{p}_").set_axis(d.index))
    return pd.concat(out, axis=1).astype(float)


def fit_predict_vanilla(train, test_frames, t0):
    train = train.dropna(subset=["temp_f"])
    model = Ridge(alpha=1e-3).fit(vanilla_design(train, t0), train["load_mw"])
    preds = []
    for f in test_frames:
        d = pd.DataFrame({"temp_f": f["temp_f"].interpolate(limit_direction="both").to_numpy()}, index=f.index)
        d["dow"], d["hour"], d["month"] = d.index.dayofweek, d.index.hour, d.index.month
        preds.append(model.predict(vanilla_design(d, t0)))
    return np.mean(preds, axis=0)


def month_level(df: pd.DataFrame, days: int = 28) -> pd.Series:
    """For each hour: mean load over the `days` days before the start of its month.

    Known at the forecast origin, so dividing by it removes slow level shifts (several
    commercial classes fell 40-50% between 2021 and 2024) without any look-ahead.
    """
    load = df["load_mw"]
    months = df.index.to_period("M").to_timestamp()
    lv = {m: load.loc[(load.index >= m - pd.Timedelta(days=days)) & (load.index < m)].mean()
          for m in months.unique()}
    return pd.Series([lv[m] for m in months], index=df.index)


def make_gbm():
    return HistGradientBoostingRegressor(max_iter=250, learning_rate=0.08, max_depth=8,
                                         min_samples_leaf=30, l2_regularization=1.0, random_state=42)


def peak_weights(y: pd.Series) -> np.ndarray:
    return np.where(y >= y.quantile(PEAK_Q), PEAK_WEIGHT, 1.0)


def fit_gbm(train, cols, peak=False):
    w = peak_weights(train["load_mw"]) if peak else None
    return make_gbm().fit(train[cols], train["load_mw"], sample_weight=w)


def predict_frames(model, test, frames, cols, upper=False):
    """Average prediction over weather frames. upper=True returns the 90th percentile across
    scenarios instead - a peak-planning forecast ("how high could this hour plausibly go")."""
    if not any(c in WEATHER for c in cols):
        return model.predict(test[cols])
    preds = []
    for f in frames:
        x = test.copy()
        x[WEATHER] = f[WEATHER].to_numpy()
        preds.append(model.predict(x[cols]))
    return np.quantile(preds, 0.9, axis=0) if upper else np.mean(preds, axis=0)


# ---------------------------------------------------------------- metrics

def score(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    peak = y >= np.quantile(y, 0.90)
    return {
        "wape": 100 * np.abs(y - p).sum() / np.abs(y).sum(),
        "mae": np.abs(y - p).mean(),
        "peak_mae": np.abs(y - p)[peak].mean(),
        "peak_wape": 100 * np.abs(y - p)[peak].sum() / y[peak].sum(),
        "peak_bias": (p - y)[peak].mean(),
        "bias": (p - y).mean(),
    }


# ---------------------------------------------------------------- runner

def run(classes, sets, weather_modes, methods, origins=ORIGINS, extra=None, out_name="backtest"):
    rows, preds_out = [], []
    for rc in classes:
        df = load_frame(rc)
        t0 = df.index.min()
        for origin in origins:
            train, test = split(df, origin)
            if len(test) < 24 * 20 or len(train) < 24 * 365:
                continue
            y = test["load_mw"].to_numpy()

            def rec(method, fset, wmode, p):
                rows.append(dict(rate=rc, origin=origin.strftime("%Y-%m"), method=method,
                                 features=fset, weather=wmode, n=len(y), **score(y, p)))
                preds_out.append(pd.DataFrame({"rate": rc, "method": method, "features": fset,
                                               "weather": wmode, "actual": y, "pred": p}, index=test.index))

            if "baselines" in methods:
                rec("base_longrun", "-", "-", baseline(train, test))
                rec("base_recent4w", "-", "-", baseline(train, test, 4))
                rec("base_recent8w", "-", "-", baseline(train, test, 8))
            frames = {w: weather_for_test(test.index, origin, w) for w in weather_modes}
            if "vanilla" in methods:
                for w in weather_modes:
                    rec("vanilla", "temp+cal", w, fit_predict_vanilla(train, frames[w], t0))
            for fset in (sets if "gbm" in methods else []):
                cols = FEATURE_SETS[fset]
                for peak in ([False, True] if "gbm_peak" in methods else [False]):
                    if peak and fset != "wx_cal":
                        continue
                    model = fit_gbm(train, cols, peak)
                    for w in (weather_modes if any(c in WEATHER for c in cols) else ["none"]):
                        p = predict_frames(model, test, frames.get(w, [test]), cols)
                        rec("gbm_peak" if peak else "gbm", fset, w, p)
                        if w == "scenarios" and fset == "wx_cal" and not peak:
                            rec("gbm_upper", fset, w, predict_frames(model, test, frames[w], cols, upper=True))
            if "gbm_level" in methods:
                lv_train = month_level(df).reindex(train.index)
                lv_test = month_level(df).reindex(test.index).to_numpy()
                tr = train.assign(load_mw=train["load_mw"] / lv_train).dropna(subset=["load_mw"])
                for fset in sets:
                    cols = FEATURE_SETS[fset]
                    for peak in (False, True):
                        if peak and fset != "wx_cal":
                            continue
                        model = fit_gbm(tr, cols, peak)
                        wmodes = weather_modes if any(c in WEATHER for c in cols) else ["none"]
                        for w in wmodes:
                            p = predict_frames(model, test, frames.get(w, [test]), cols) * lv_test
                            rec("gbm_level_peak" if peak else "gbm_level", fset, w, p)
                            if w == "scenarios" and fset == "wx_cal" and not peak:
                                rec("gbm_level_upper", fset, w,
                                    predict_frames(model, test, frames[w], cols, upper=True) * lv_test)
            if extra:
                for method, fset, w, p in extra(rc, df, train, test, frames):
                    rec(method, fset, w, p)
        print(f"[backtest] {rc} done ({time.strftime('%H:%M:%S')})", flush=True)

    RESULTS_DIR.mkdir(exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_DIR / f"{out_name}_scores.csv", index=False)
    pd.concat(preds_out).rename_axis("Date").to_csv(RESULTS_DIR / f"{out_name}_predictions.csv.gz")
    return res


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    return (res.groupby(["rate", "method", "features", "weather"])
            [["wape", "peak_wape", "peak_bias"]].agg(["mean", "std"]).round(2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classes", nargs="+", default=["Res"])
    ap.add_argument("--all", action="store_true", help="all 11 classes, all feature sets")
    ap.add_argument("--sets", nargs="+", default=["wx_cal"], choices=list(FEATURE_SETS))
    ap.add_argument("--weather", nargs="+", default=["scenarios", "climatology"],
                    choices=["scenarios", "climatology", "observed"])
    ap.add_argument("--methods", nargs="+", default=["baselines", "vanilla", "gbm", "gbm_peak", "gbm_level"])
    ap.add_argument("--out", default="backtest")
    a = ap.parse_args()
    classes = config.RATE_CLASSES if a.all else a.classes
    sets = list(FEATURE_SETS) if a.all else a.sets
    res = run(classes, sets, a.weather, a.methods, out_name=a.out)
    print(summarize(res).to_string())


if __name__ == "__main__":
    main()
