"""Streamlit demo for the JCP&L load forecasting models.

Run with:  streamlit run app.py
Needs the raw data unzipped under data/raw/ (see README).
"""

import pandas as pd
import streamlit as st

from src import config, features
from src import model as model_mod

st.set_page_config(page_title="JCP&L Load Forecasting", layout="wide")
st.title("JCP&L hourly load forecasting")
st.caption("Forecasting how much electricity each JCP&L customer group will use, hour by hour. Start on the first tab.")

MODEL_LABELS = {"tree": "Decision tree (baseline)", "forest": "Random forest", "forest_tuned": "Random forest (tuned)", "gbm": "Gradient boosting"}

tab_studio, tab_board, tab_delta, tab_quick, tab_bt = st.tabs(["Forecast studio", "Scoreboard", "LSTM benchmark on Delta",
                                                             "Quick model test (needs raw data)", "Monthly backtest (full results)"])

with st.sidebar:
    st.header("Quick model test settings")
    rate = st.selectbox("Rate class", config.RATE_CLASSES)
    horizon = st.radio("Forecast horizon (days)", config.HORIZONS_DAYS, index=len(config.HORIZONS_DAYS) - 1,
                       horizontal=True)
    model_name = st.selectbox("Model", list(MODEL_LABELS), format_func=MODEL_LABELS.get)
    wx_options = ["observed", "typical", "none"] + (["forecast"] if config.FORECAST_WEATHER_FILE.exists() else [])
    wx_labels = {"observed": "Observed (what actually happened)",
                 "typical": "Typical (month/hour average, no look-ahead)",
                 "forecast": "Day-ahead forecast (archived, no look-ahead)",
                 "none": "No weather (calendar + hour only)"}
    weather = st.radio("Weather in the test window", wx_options, format_func=wx_labels.get)
    st.caption("Observed weather is better than a real forecaster would have. "
               "Typical and forecast weather are fair stand-ins for not knowing it.")


@st.cache_data(show_spinner="Loading data...")
def get_dataset(rate_class: str):
    return features.build_dataset(rate_class)


@st.cache_data(show_spinner="Training model...")
def run_eval(rate_class: str, h: int, name: str, wx: str):
    df, cols = get_dataset(rate_class)
    res = model_mod.evaluate_horizons(df, cols, horizons_days=(h,), model_name=name, weather=wx, verbose=False)
    res = res[h]
    res.pop("model")  # not needed for display
    return res



METHOD_LABELS = {
    "base_longrun": "Weekday/hour avg, all history (Week 9 baseline)",
    "base_recent4w": "Weekday/hour avg, last 4 weeks",
    "base_recent8w": "Weekday/hour avg, last 8 weeks",
    "vanilla": "Hong vanilla regression",
    "gbm": "Gradient boosting",
    "gbm_peak": "Gradient boosting, peak-weighted loss",
    "gbm_upper": "Gradient boosting, upper weather scenario",
    "gbm_level": "Gradient boosting, level-adjusted (recommended)",
    "gbm_level_peak": "Level-adjusted, peak-weighted loss",
    "gbm_level_upper": "Level-adjusted, upper weather scenario (peak planning)",
    "lstm": "LSTM",
    "lstm_peak": "LSTM, peak-weighted loss",
}
RESULTS = config.MODELS_DIR.parent / "results"

# ------------------------------------------------------------------ bundled results (work without the raw data)
BUNDLE = config.MODELS_DIR.parent / "results" / "app_bundle"
BUNDLE_LABELS = {"base_longrun": "All-history weekday/hour average (Week 9 baseline)",
                 "base_recent4w": "Last-4-weeks weekday/hour average",
                 "gbm_level": "Gradient boosting, level-adjusted (recommended)"}


@st.cache_data
def load_bundle():
    f = BUNDLE / "forecasts.csv.gz"
    if not f.exists():
        return None
    return pd.read_csv(f, parse_dates=["Date"])


def month_metrics(actual, pred):
    err = pred - actual
    top = actual >= actual.quantile(0.9)
    return {"WAPE %": 100 * err.abs().sum() / actual.sum(), "MAE (MW)": err.abs().mean(),
            "Bias (MW)": err.mean(), "Peak WAPE %": 100 * err[top].abs().sum() / actual[top].sum(),
            "Peak bias (MW)": err[top].mean()}


def rating(w):
    return ("Excellent", "green") if w < 5 else ("Good", "green") if w < 10 else ("Fair", "orange") if w < 20 else ("Poor", "red")


with tab_studio:
    fc = load_bundle()
    if fc is None:
        st.error("results/app_bundle/forecasts.csv.gz not found.")
    else:
        with st.expander("New here? How to read this page", expanded=False):
            st.markdown(
                "- **What is being predicted:** how much electricity (in megawatts, MW) one group of JCP&L customers uses each hour.\n"
                "- **Rate class:** the customer group, for example *Res* = homes and *GSC* = small commercial.\n"
                "- **How the test works:** for each month we hide the real numbers, make a forecast from earlier data only, then compare it with what really happened.\n"
                "- **Average miss (WAPE):** on average, how far off the forecast was, as a % of real load. 5% means a typical hour was within about 5%. Lower is better.\n"
                "- **Peak hours:** the busiest 10% of hours. They matter most for planning, and they are the hardest to get right.")
        c1, c2, c3 = st.columns([1, 1, 2])
        s_rate = c1.selectbox("Customer group (rate class)", config.RATE_CLASSES, key="s_rate",
                              help="Res = residential. G* = commercial and industrial groups. Pick one to see its forecast.")
        sub = fc[fc["rate"] == s_rate].set_index("Date").sort_index()
        months = sorted(sub.index.strftime("%Y-%m").unique())
        s_month = c2.select_slider("Month to forecast", months, value=months[-1], key="s_month")
        s_methods = c3.multiselect("Forecasts to compare", list(BUNDLE_LABELS), default=["gbm_level", "base_longrun"],
                                   format_func=BUNDLE_LABELS.get, key="s_methods",
                                   help="The first one you pick is the main forecast used in the summary below.")
        with st.expander("Optional: what-if controls and uncertainty band"):
            w1, w2, w3 = st.columns(3)
            level = w1.slider("Raise or lower the whole forecast (%)", -30, 30, 0, key="s_level")
            peak_boost = w2.slider("Raise only the busiest hours (%)", 0, 40, 0, key="s_peak",
                                   help="Raises the forecast in the busiest 10% of hours of the month.")
            band = w3.checkbox("Show a likely range (from past errors)", value=True, key="s_band")
        cur = sub[sub.index.strftime("%Y-%m") == s_month]
        past = sub[sub.index.strftime("%Y-%m") < s_month]
        if not s_methods:
            st.info("Choose at least one forecast to compare.")
        else:
            act = cur["actual"].astype(float)
            chart = pd.DataFrame({"Actual": act})
            rows, preds = [], {}
            for m in s_methods:
                p = cur[m].astype(float) * (1 + level / 100)
                p = p.where(p < p.quantile(0.9), p * (1 + peak_boost / 100))
                chart[BUNDLE_LABELS[m]] = p
                preds[m] = p
                rows.append({"Forecast": BUNDLE_LABELS[m], **month_metrics(act, p)})
            main = s_methods[0]
            mm = rows[0]
            word, color = rating(mm["WAPE %"])
            st.subheader(f"{s_rate}, {s_month}")
            msg = (f":{color}[**{word}**] The main forecast was off by **{mm['WAPE %']:.1f}%** on average, about **{mm['MAE (MW)']:.0f} MW** "
                   f"in a typical hour (real load averaged {act.mean():.0f} MW). ")
            pb = mm["Peak bias (MW)"]
            if abs(pb) >= 0.03 * act[act >= act.quantile(0.9)].mean():
                msg += (f"In the busiest hours it ran **{abs(pb):.0f} MW too {'low' if pb < 0 else 'high'}** on average"
                        f"{', so it would have under-prepared for peaks' if pb < 0 else ', so it would have over-prepared'}. ")
            else:
                msg += "In the busiest hours it was close to the real level. "
            if len(rows) > 1:
                other = rows[1]
                diff = other["WAPE %"] - mm["WAPE %"]
                msg += (f"Compared with **{other['Forecast']}** ({other['WAPE %']:.1f}%), it was "
                        f"{'**better** by' if diff > 0 else '**worse** by'} {abs(diff):.1f} points.")
            st.markdown(msg)
            if band and len(past) > 24:
                resid = (past["actual"] - past[main]).astype(float)
                q = resid.groupby(resid.index.hour).quantile([0.1, 0.9]).unstack()
                h = cur.index.hour
                chart["Likely low"] = chart[BUNDLE_LABELS[main]].values + q[0.1].reindex(h).values
                chart["Likely high"] = chart[BUNDLE_LABELS[main]].values + q[0.9].reindex(h).values
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Average miss", f"{mm['WAPE %']:.1f}%", help="WAPE. Typical size of the error as a % of real load. Lower is better.")
            k2.metric("Miss in busy hours", f"{mm['Peak WAPE %']:.1f}%", help="Same measure, only for the busiest 10% of hours.")
            k3.metric("Typical error", f"{mm['MAE (MW)']:.1f} MW", help="Average size of the miss in megawatts.")
            k4.metric("Busy-hour lean", f"{pb:+.0f} MW", help="Negative means the forecast was too low at peak. Positive means too high.")
            t_all, t_day, t_miss = st.tabs(["Whole month", "A typical day", "Biggest misses"])
            with t_all:
                st.caption("The "Actual" line is what really happened. The other lines are the forecasts. The closer they sit to it, the better.")
                st.line_chart(chart)
            with t_day:
                st.caption("Average load for each hour of the day across the month. Shows whether the forecast gets the daily shape (morning, evening peak) right.")
                day = pd.DataFrame({"Actual": act.groupby(act.index.hour).mean()})
                for m in s_methods:
                    day[BUNDLE_LABELS[m]] = preds[m].groupby(preds[m].index.hour).mean()
                day.index.name = "Hour of day (0 = midnight)"
                st.line_chart(day)
            with t_miss:
                st.caption("The 8 hours where the main forecast was furthest from reality. Look for patterns, like heat waves or holidays.")
                miss = pd.DataFrame({"Actual (MW)": act, "Forecast (MW)": preds[main]})
                miss["Miss (MW)"] = miss["Forecast (MW)"] - miss["Actual (MW)"]
                miss["Miss (%)"] = 100 * miss["Miss (MW)"] / miss["Actual (MW)"]
                miss = miss.reindex(miss["Miss (MW)"].abs().sort_values(ascending=False).index).head(8)
                miss.index = miss.index.strftime("%a %b %d, %I %p")
                st.dataframe(miss.round(1), use_container_width=True)
            with st.expander("Full numbers for each forecast"):
                st.dataframe(pd.DataFrame(rows).set_index("Forecast").round(1), use_container_width=True)
            st.download_button("Download this forecast (CSV)", chart.round(1).to_csv().encode(),
                               file_name=f"forecast_{s_rate}_{s_month}.csv")


with tab_board:
    sc = pd.read_csv(BUNDLE / "scores.csv") if (BUNDLE / "scores.csv").exists() else None
    if sc is None:
        st.error("results/app_bundle/scores.csv not found.")
    else:
        sc["label"] = (sc["method"].map(METHOD_LABELS).fillna(sc["method"]) + " [" + sc["features"] + ", " + sc["weather"] + "]"
                       ).str.replace(" [-, -]", "", regex=False)
        metric = st.radio("Metric (mean over the 12 monthly forecasts, lower is better)",
                          ["wape", "peak_wape"], format_func={"wape": "WAPE (all hours)", "peak_wape": "Peak-hour WAPE"}.get, horizontal=True)
        tbl = sc.pivot_table(index="label", columns="rate", values=metric, aggfunc="mean")[config.RATE_CLASSES]
        tbl["Mean"] = tbl.mean(axis=1)
        tbl = tbl.sort_values("Mean")
        st.dataframe(tbl.round(1).style.background_gradient(cmap="RdYlGn_r", axis=None), use_container_width=True)
        st.bar_chart(tbl["Mean"].rename("Mean error across 11 classes (%)"))
        st.caption("LSTM rows cover only the classes that finished training. Unknown test-month weather is replaced by past-year scenarios.")


# ------------------------------------------------------------------ Delta LSTM benchmark tab
with tab_delta:
    st.subheader("100-epoch LSTM benchmark, all 11 rate classes (run on NCSA Delta)")
    st.caption("Teammate's script (newark_load_recent_history.py): three LSTMs, 48-hour lookback, one test month (744 hours). "
               "'Average weather' guesses the weather from month/hour averages (the realistic month-ahead case). "
               "'Known weather' uses the true weather and is optimistic.")
    bench_file = RESULTS / "delta_lstm_benchmark_wape.csv"
    if not bench_file.exists():
        st.info("results/delta_lstm_benchmark_wape.csv not found.")
    else:
        b = pd.read_csv(bench_file).set_index("rate_class")
        names = {"baseline_wape": "Script baseline",
                 "weather_only_scenario": "LSTM weather only (average weather)",
                 "multivariate_scenario": "LSTM multivariate (average weather)",
                 "recent_load_scenario": "LSTM + recent load (average weather)",
                 "multivariate_observed": "LSTM multivariate (known weather)",
                 "recent_load_observed": "LSTM + recent load (known weather)"}
        shown = st.multiselect("Series to show", list(names), default=["baseline_wape", "multivariate_scenario", "recent_load_scenario"],
                               format_func=names.get)
        if shown:
            st.bar_chart(b[shown].rename(columns=names))
        m1, m2, m3 = st.columns(3)
        m1.metric("Script baseline (mean WAPE)", f"{b['baseline_wape'].mean():.1f}%")
        m2.metric("LSTM multivariate, average weather", f"{b['multivariate_scenario'].mean():.1f}%",
                  f"{b['multivariate_scenario'].mean() - b['baseline_wape'].mean():.1f} pts vs baseline", delta_color="inverse")
        m3.metric("LSTM + recent load, average weather", f"{b['recent_load_scenario'].mean():.1f}%",
                  f"{b['recent_load_scenario'].mean() - b['multivariate_scenario'].mean():+.1f} pts vs multivariate", delta_color="inverse")
        st.dataframe(b.rename(columns=names).round(1), use_container_width=True)
        st.warning("Read with care: one test month and one training run per class, so single classes are noisy (GPI swings between "
                   "4.7% and 24.2%). This is not directly comparable to the 12-month backtest tab. Recent load helps only when the "
                   "weather is known; with guessed weather it is worse on average.")


with tab_quick:
    try:
        df, feature_cols = get_dataset(rate)
    except FileNotFoundError:
        st.info("Raw data not found, so live model training is off here. Unzip Data-Load_Prediction.zip into data/raw/ (see README) to enable it. The other tabs work without it.")
        st.stop()

    res = run_eval(rate, horizon, model_name, weather)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MAPE", f"{res['mape'] * 100:.1f}%")
    c2.metric("WAPE", f"{res['wape'] * 100:.1f}%")
    c3.metric("MAE", f"{res['mae']:.1f} MW")
    c4.metric("RMSE", f"{res['rmse']:.1f} MW")

    st.subheader(f"Predicted vs actual load: last {horizon} days ({rate})")
    chart = pd.DataFrame({"Actual": res["y_true"], "Predicted": res["y_pred"]})
    st.line_chart(chart)

    left, right = st.columns(2)
    with left:
        st.subheader("What drives the prediction")
        st.bar_chart(res["importances"].head(8))
    with right:
        st.subheader("Average error by hour of day")
        err = (res["y_true"] - res["y_pred"]).abs().groupby(res["y_true"].index.hour).mean()
        st.bar_chart(err.rename("MAE (MW)"))

    with st.expander("Compare all models on this setup"):
        rows = []
        for name in model_mod.MODEL_NAMES:
            r = run_eval(rate, horizon, name, weather)
            rows.append({"model": MODEL_LABELS[name], "MAPE %": r["mape"] * 100, "WAPE %": r["wape"] * 100,
                         "MAE (MW)": r["mae"], "RMSE (MW)": r["rmse"]})
        st.dataframe(pd.DataFrame(rows).set_index("model").round(2))

    st.caption(f"Training data excludes {config.COVID_START} to {config.COVID_END} (COVID). "
               "Splits are chronological, never random.")


# ------------------------------------------------------------------ monthly backtest tab



@st.cache_data
def load_scores():
    files = sorted(RESULTS.glob("*_scores.csv"))
    if not files:
        return None
    s = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    s["label"] = (s["method"].map(METHOD_LABELS).fillna(s["method"]) + " [" + s["features"]
                  + ", " + s["weather"] + "]").str.replace(" [-, -]", "", regex=False)
    return s.drop_duplicates(["rate", "origin", "label"], keep="last")


@st.cache_data
def load_predictions(rate_class):
    frames = []
    for f in RESULTS.glob("*_predictions.csv.gz"):
        p = pd.read_csv(f, parse_dates=["Date"])
        frames.append(p[p["rate"] == rate_class])
    return pd.concat(frames) if frames else None


with tab_bt:
    scores = load_scores()
    if scores is None:
        st.info("No backtest results yet. Run: python -m src.backtest --all (and python -m src.lstm_model)")
        scores = pd.DataFrame(columns=["rate", "origin", "label", "wape", "peak_wape", "peak_bias"])
    st.caption("Each month from June 2023 to May 2024 is forecast using only data from before that month. "
               "Unknown test-month weather is replaced by past-year weather scenarios or climatology.")
    if scores.empty:
        st.stop()
    bt_rate = st.selectbox("Rate class ", sorted(scores["rate"].unique()),
                           index=sorted(scores["rate"].unique()).index("Res") if "Res" in scores["rate"].values else 0)
    sub = scores[scores["rate"] == bt_rate]
    summary = (sub.groupby("label")[["wape", "peak_wape", "peak_bias"]].agg(["mean", "std"]).round(1)
               .sort_values(("wape", "mean")))
    summary.columns = ["WAPE % (mean)", "WAPE % (sd)", "Peak-hour WAPE % (mean)", "Peak-hour WAPE % (sd)",
                       "Peak bias (mean)", "Peak bias (sd)"]
    st.subheader("Average over 12 monthly forecasts")
    st.dataframe(summary, use_container_width=True)

    default = [l for l in summary.index[:3]] + [l for l in summary.index if "Week 9 baseline" in l]
    chosen = st.multiselect("Compare methods", list(summary.index), default=list(dict.fromkeys(default)))
    if chosen:
        st.subheader("WAPE by forecast month")
        st.line_chart(sub[sub["label"].isin(chosen)].pivot_table(index="origin", columns="label", values="wape"))

        st.subheader("Actual vs forecast for one month")
        month = st.select_slider("Month", sorted(sub["origin"].unique()), value=sorted(sub["origin"].unique())[-1])
        preds = load_predictions(bt_rate)
        if preds is None:
            st.info("Prediction files not found (results/*_predictions.csv.gz).")
        else:
            preds["label"] = (preds["method"].map(METHOD_LABELS).fillna(preds["method"]) + " [" + preds["features"]
                              + ", " + preds["weather"] + "]").str.replace(" [-, -]", "", regex=False)
            m = preds[(preds["Date"].dt.strftime("%Y-%m") == month) & preds["label"].isin(chosen)]
            if not m.empty:
                wide = m.pivot_table(index="Date", columns="label", values="pred")
                wide.insert(0, "Actual", m.groupby("Date")["actual"].first())
                st.line_chart(wide)
