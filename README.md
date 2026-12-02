# JCP&L Hourly Load Forecasting

Semester project: predicting hourly electricity load (MW) for JCP&L (Jersey
Central Power & Light, a New Jersey utility) by rate class, using weather and
calendar features.

## Project structure

```
src/
  config.py          paths, rate class list, COVID window, horizons
  data_loaders.py     loaders for load, weather, and date-category data
  features.py          COVID exclusion, time features, dataset assembly
  model.py              train/evaluate tree / forest / forest_tuned / gbm per horizon
  run_pipeline.py       CLI entry point - ties it all together
  extra_features.py   customers / economic / generation predictors with release delays
  backtest.py         12-month rolling-origin backtest, baselines, vanilla, gbm, gbm_level
  lstm_model.py       LSTM (PyTorch) plugged into the backtest
scripts/
  fetch_forecast_weather.py   downloads archived day-ahead forecasts (needs internet)
  delta/                       Slurm job + merge script for NCSA Delta
results/               backtest scores (CSV)
app.py                 Streamlit demo (streamlit run app.py)
data/
  raw/                 unzipped source data (gitignored - see Setup)
  processed/            pickled cleaned datasets (gitignored, regenerated on run)
models/                pickled trained models (gitignored, regenerated on run)
```

## Setup

1. Clone the repo and install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Unzip the provided `Data-Load_Prediction.zip` so the folder structure is:
   ```
   data/raw/Data/Predict - y/...
   data/raw/Data/Predict With - X/...
   ```
   (The raw data is not committed to the repo - it's listed in `.gitignore`
   since it's large and not ours to publish. Each teammate unzips it locally.)

## Running

```bash
# Single rate class (default: Res)
python -m src.run_pipeline --rate Res

# A specific rate class
python -m src.run_pipeline --rate GPC

# All 11 rate classes, with a summary table at the end
python -m src.run_pipeline --all
```

Each run prints MAE/RMSE/MAPE and the top feature importances at the 7/15/30-day
out-of-sample horizons, and pickles the cleaned dataset (`data/processed/`) and
trained models (`models/`) for that rate class.

### Other models and weather options

```bash
python -m src.run_pipeline --rate Res --model forest         # random forest
python -m src.run_pipeline --rate Res --model forest_tuned   # random forest tuned for no look-ahead
python -m src.run_pipeline --rate Res --model gbm            # gradient boosting
python -m src.run_pipeline --rate Res --weather typical      # month/hour average weather in the test window
python -m src.run_pipeline --rate Res --weather none         # no weather features at all
python -m src.run_pipeline --rate Res --weather forecast     # archived day-ahead forecast (fetch first, below)
```

Models are always trained on observed weather. The `--weather` option only
changes what the model sees in the test window:

- `observed`: the weather that actually happened (optimistic - a real forecaster would not know it)
- `typical`: training average for the same month and hour
- `none`: weather features dropped, calendar + hour only
- `forecast`: what a weather model predicted 24 hours earlier (most realistic)

### Day-ahead forecast weather (new data)

```bash
python scripts/fetch_forecast_weather.py
```

Downloads archived day-ahead forecasts for Newark from the
[Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api)
(built on national weather service models such as NOAA GFS and ECMWF IFS; free
for non-commercial use, cite Open-Meteo, CC BY 4.0) into
`data/external/newark_dayahead_forecast.csv` (gitignored). It only covers the
test window, since the models are still trained on the Newark station data.
Most models are archived from January 2024, so this works for the final
7/15/30-day test windows (May 2024).

## Demo app

```bash
streamlit run app.py
```

Pick a rate class, horizon, model and weather setting to see predicted vs actual
load, MAPE/WAPE/MAE/RMSE, feature importance, error by hour, and a side-by-side
model comparison.

## Monthly backtest (response to Week 9 feedback)

```bash
python -m src.backtest --all          # 11 classes x 12 monthly forecasts, all methods and feature sets
python -m src.lstm_model              # LSTM (needs: pip install torch), Residential by default
```

Each month from June 2023 to May 2024 (the same 12 months for every class) is forecast
using only data from before that month. Results go to `results/*_scores.csv`
(and large `*_predictions.csv.gz` files, gitignored). The demo app has a
"Monthly backtest" tab that reads them.

- **Baselines**: weekday/hour average over all history (Week 9) and over the last 4 or 8 weeks
- **Feature groups, one at a time** (`--sets`): `cal`, `wx_cal`, `wx_cal_cust`, `wx_cal_econ`,
  `wx_cal_gen`, `wx_cal_all`. Monthly/annual predictors use assumed publication delays
  (`src/extra_features.py`), so a forecast only sees values already published
- **Unknown weather**: `scenarios` (past years' weather for the same dates, predictions
  averaged; GEFCom2014-style) or `climatology` (month/hour average; Week 9 method)
- **Peak hours**: every result reports overall WAPE and top-10%-hour WAPE and bias.
  `gbm_peak`/`lstm_peak` use a peak-weighted loss; `*_upper` uses the 90th percentile
  across weather scenarios
- **Recommended model**: `gbm_level`, gradient boosting that predicts load relative to the
  4 weeks before the forecast month, which handles the 40-50% level drop in several
  commercial classes since 2021

### Running the LSTM on NCSA Delta

`scripts/delta/lstm_backtest.slurm` runs one job per rate class in parallel on the Delta
CPU partition, with full training (up to 100 epochs, early stopping) and 3 seeds. Edit
the `--account` line (run `accounts` on a login node), then follow the setup and submit
steps in the comments at the top of the file. Combine results afterwards with
`python -m scripts.delta.merge_results`.

## Approach

- **Target**: cleaned hourly load per rate class (`Predict - y/Cleaned Up - JCPL/`)
- **Features**: Newark hourly temperature/dew point/humidity, plus calendar
  features (weekday/weekend, month, holiday)
- **Modeling**: a separate `DecisionTreeRegressor` per rate class (load
  behavior differs meaningfully by class - see `--all` summary)
- **COVID exclusion**: March 2020 - June 2021 is excluded from training as a
  non-representative demand period (adjust in `src/config.py` if the group
  agrees on a different window)
- **Evaluation**: chronological (not random) train/test splits, tested
  out-of-sample at 7, 15, and 30 days, to mimic real forecasting conditions

## Known data quirks (already handled in `data_loaders.py`)

- **Weather timestamp formats differ by year**: 2019/2022/2023 use
  `YYYY-MM-DD H:MM AM/PM`, while 2020/2021/2024 use `M/D/YYYY H:MM` (24h).
  Parsing all years together with one inferred format silently drops
  whichever years don't match - each file is parsed individually instead.
- **DST**: load data is resampled to hourly with `.mean()` (averages the
  duplicate "fall back" hour) and `.interpolate()` (fills the missing
  "spring forward" hour).
- **Weather station readings** land at irregular minutes (e.g. `:51`) and
  are resampled to the top of each hour.

## Next steps

- Wire in the `Energy/` files (monthly generation by source, customer
  account counts) as additional features for longer-horizon / trend context
- Compare against a CNN/CRNN sequence model as a stretch goal (see project notes)
