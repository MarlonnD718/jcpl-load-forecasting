"""Demo: what the LSTM forecasts looked like, class by class (NCSA Delta, 100 epochs).

Run:  pip install -r demo/requirements.txt && streamlit run demo/app.py
Reads the CSV files in results/delta_all_classes_100epoch/.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent / "results" / "delta_all_classes_100epoch"
CLASSES = ["Res", "GPC", "GPI", "GSC", "GSI", "GSTC", "GSTI", "GTC", "GTI", "CIEP", "RSCP"]
DESC = {"Res": "Residential homes", "GPC": "General primary, commercial", "GPI": "General primary, industrial",
        "GSC": "General secondary, commercial", "GSI": "General secondary, industrial",
        "GSTC": "General secondary, time-of-use, commercial", "GSTI": "General secondary, time-of-use, industrial",
        "GTC": "General transmission, commercial", "GTI": "General transmission, industrial",
        "CIEP": "Contract / interruptible / energy program", "RSCP": "Residential special / controlled program"}
MODELS = {"baseline": "Simple baseline",
          "weather_scenario": "LSTM: weather only",
          "multivariate_scenario": "LSTM: weather + calendar (recommended)",
          "recent_load_scenario": "LSTM: + recent load",
          "multivariate_observed": "LSTM: weather + calendar (real weather, best case)",
          "recent_load_observed": "LSTM: + recent load (real weather, best case)"}
SUMMARY_COL = {"baseline": "baseline", "weather_scenario": "weather_scenario", "multivariate_scenario": "multivariate_scenario",
               "recent_load_scenario": "recent_load_scenario", "multivariate_observed": "multivariate_observed",
               "recent_load_observed": "recent_load_observed"}

st.set_page_config(page_title="JCP&L LSTM forecast results", layout="wide")
st.title("JCP&L hourly load: how well did the forecasts do?")
st.caption("Three LSTM neural networks, trained on NCSA Delta (100 epochs), tested on one 744-hour month per class (May 2024 for nine classes, December 2024 for CIEP and RSCP).")


@st.cache_data
def summary():
    rows = []
    for c in CLASSES:
        s = pd.read_csv(ROOT / c / "comparison_summary.csv").iloc[0]
        rows.append({"Class": c, **{k: s[f"{k}_wape_pct"] for k in MODELS}})
    return pd.DataFrame(rows).set_index("Class")


@st.cache_data
def preds(c):
    d = pd.read_csv(ROOT / c / "test_predictions_comparison.csv", parse_dates=["timestamp_utc"])
    d["time"] = d["timestamp_utc"].dt.tz_convert("US/Eastern").dt.tz_localize(None)
    d = d.rename(columns={"weather_observed": "weather_observed", "weather_scenario": "weather_scenario"})
    return d.set_index("time").drop(columns="timestamp_utc")


@st.cache_data
def table(c, name):
    return pd.read_csv(ROOT / c / name)


def rating(w):
    return ("Excellent", "green") if w < 5 else ("Good", "green") if w < 10 else ("Fair", "orange") if w < 20 else ("Poor", "red")


tab_over, tab_class, tab_help = st.tabs(["All classes at a glance", "Look at one class", "How to read this"])
S = summary()

with tab_over:
    st.markdown("**Average miss (WAPE) by customer group, in %. Lower is better.**")
    pick = st.multiselect("Models to show", list(MODELS), default=["baseline", "multivariate_scenario", "recent_load_scenario"], format_func=MODELS.get)
    if pick:
        view = S[pick].rename(columns=MODELS)
        st.dataframe(view.round(1).style.background_gradient(cmap="RdYlGn_r", axis=None).format("{:.1f}"), use_container_width=True)
        st.bar_chart(view)
    best = S.drop(columns=["baseline"]).min(axis=1)
    beat = int((best < S["baseline"]).sum())
    m1, m2, m3 = st.columns(3)
    m1.metric("Simple baseline, average miss", f"{S['baseline'].mean():.1f}%")
    m2.metric("Best LSTM per class, average miss", f"{best.mean():.1f}%")
    m3.metric("Classes where the best LSTM beat the baseline", f"{beat} of 11")
    st.info("Each model has two versions. **Real weather** is the best case: we tell the model the weather that actually happened. "
            "**Average weather** is the realistic case when forecasting ahead: the weather is guessed from past averages, so errors go up. "
            "Adding *recent load* helps with real weather but usually hurts with guessed weather.")
    st.warning("Only one test month and one training run per class, so small gaps between models are noise. GPI is the clearest example: it swings between 4.7% and 24.2%.")

with tab_class:
    c1, c2 = st.columns([1, 2])
    cls = c1.selectbox("Customer group", CLASSES, format_func=lambda c: f"{c}: {DESC[c]}")
    models = c2.multiselect("Forecasts to draw", list(MODELS)[1:], default=["multivariate_scenario"], format_func=MODELS.get)
    show_base = c2.checkbox("Also draw the simple baseline", value=True)
    d = preds(cls)
    main = models[0] if models else "multivariate_scenario"
    err = d[main] - d["actual"]
    w = 100 * err.abs().sum() / d["actual"].sum()
    top = d["actual"] >= d["actual"].quantile(0.9)
    base_w = 100 * (d["baseline"] - d["actual"]).abs().sum() / d["actual"].sum()
    word, color = rating(w)
    pb = err[top].mean()
    msg = (f":{color}[**{word}**] **{MODELS[main]}** was off by **{w:.1f}%** on average, about **{err.abs().mean():.1f} MW** in a typical hour "
           f"(real load averaged {d['actual'].mean():.1f} MW). The simple baseline was off by {base_w:.1f}%, so this model is "
           f"{'**better**' if w < base_w else '**worse**'} by {abs(base_w - w):.1f} points. ")
    msg += (f"In the busiest 10% of hours it ran **{abs(pb):.1f} MW too {'low' if pb < 0 else 'high'}** on average.")
    st.markdown(msg)
    t1, t2, t3, t4, t5 = st.tabs(["Month view", "Zoom into a week", "A typical day", "Biggest misses", "By how far ahead"])
    cols = (["actual"] + ([ "baseline"] if show_base else []) + models)
    names = {"actual": "Actual", **MODELS}
    with t1:
        st.caption(f"Test month: {d.index[len(d)//2].strftime('%B %Y')}, Eastern time. The 'Actual' line is what really happened.")
        st.line_chart(d[cols].rename(columns=names))
    with t2:
        days = sorted(d.index.normalize().unique())
        start = st.select_slider("Week starting", days, value=days[1], format_func=lambda x: x.strftime("%b %d"))
        wk = d[(d.index >= start) & (d.index < start + pd.Timedelta(days=7))]
        st.line_chart(wk[cols].rename(columns=names))
    with t3:
        st.caption("Average load for each hour of the day. Shows whether the forecast gets the daily shape right.")
        day = d[cols].groupby(d.index.hour).mean().rename(columns=names)
        day.index.name = "Hour of day (0 = midnight)"
        st.line_chart(day)
    with t4:
        miss = pd.DataFrame({"Actual (MW)": d["actual"], "Forecast (MW)": d[main]})
        miss["Miss (MW)"] = miss["Forecast (MW)"] - miss["Actual (MW)"]
        miss["Miss (%)"] = 100 * miss["Miss (MW)"] / miss["Actual (MW)"]
        miss = miss.reindex(miss["Miss (MW)"].abs().sort_values(ascending=False).index).head(8)
        miss.index = miss.index.strftime("%a %b %d, %I %p")
        st.caption("The 8 hours furthest from reality for the selected forecast.")
        st.dataframe(miss.round(1), use_container_width=True)
    with t5:
        lt = table(cls, "lead_time_metrics.csv")
        lt = lt[lt["model"].isin(["baseline"] + [m for m in models])]
        piv = lt.pivot_table(index="lead_bucket", columns="model", values="wape_pct")
        piv = piv.rename(columns=MODELS)
        st.caption("Average miss (%) for the first week, second week and so on of the test month. Longer lead = harder.")
        st.dataframe(piv.round(1), use_container_width=True)
        st.bar_chart(piv)
    pk = table(cls, "peak_metrics.csv")
    pk = pk[pk["model"].isin(["baseline"] + models)].copy()
    pk["model"] = pk["model"].map(MODELS)
    with st.expander("Peak hours: how high did the forecast reach?"):
        st.caption("Actual vs forecast month peak (MW). If the forecast peak is lower than the actual peak, it under-prepares for the busiest hour.")
        st.dataframe(pk[["model", "actual_month_peak", "forecast_month_peak", "wape_pct", "signed_bias"]].rename(
            columns={"model": "Model", "actual_month_peak": "Actual peak (MW)", "forecast_month_peak": "Forecast peak (MW)",
                     "wape_pct": "Peak-hour miss (%)", "signed_bias": "Lean (MW, negative = too low)"}).round(1),
            use_container_width=True, hide_index=True)
    st.download_button("Download hourly predictions (CSV)", d.round(2).to_csv().encode(), file_name=f"{cls}_test_month_predictions.csv")

with tab_help:
    st.markdown("""
**What is being predicted:** electricity use (megawatts, MW) each hour for one group of JCP&L customers.

**Models:**
- *Simple baseline*: the script's reference forecast, to beat.
- *LSTM weather only*: a neural network that sees only weather.
- *LSTM weather + calendar*: adds hour, weekday and holidays. This is the best all-round model.
- *LSTM + recent load*: also sees the previous 48 hours of real load.

**Average miss (WAPE):** total absolute error divided by total real load. 5% means hours were typically within about 5% of the real value.

**Peak hours:** the busiest 10% of hours. They matter most for planning.

**Limits:** one test month per class (May 2024, or December 2024 for CIEP and RSCP), one training run per class, so treat small differences as noise.
""")
