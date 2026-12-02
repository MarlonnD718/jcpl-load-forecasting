"""Download archived day-ahead weather forecasts for Newark (Open-Meteo Previous Runs API).

For each hour, this is the temperature / dew point / humidity that the weather model
predicted 24 hours earlier ("previous_day1"). It lets the demo test the load model with
weather a real forecaster would have had, instead of weather that already happened.

Source: Open-Meteo Previous Runs API, https://open-meteo.com/en/docs/previous-runs-api
(built on national weather services' model output, e.g. NOAA GFS, ECMWF IFS).
Free for non-commercial use - cite Open-Meteo (CC BY 4.0 data licence).
Most models are archived from January 2024; GFS temperature goes back to March 2021.

Usage (needs internet):
    python scripts/fetch_forecast_weather.py                       # last 40 days of the load data
    python scripts/fetch_forecast_weather.py --start 2024-04-15 --end 2024-05-31
    python scripts/fetch_forecast_weather.py --model gfs_seamless  # a specific model
"""

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402

URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
NEWARK = (40.6895, -74.1745)  # Newark Liberty airport, same station area as the weather files
VARS = {"temp_f": "temperature_2m", "dew_point_f": "dew_point_2m", "humidity": "relative_humidity_2m"}


def parse_response(payload: dict, lead_days: int = 1) -> pd.DataFrame:
    """Turn the API JSON into a DataFrame with the pipeline's column names."""
    hourly = payload["hourly"]
    df = pd.DataFrame({"Date": pd.to_datetime(hourly["time"])})
    for col, var in VARS.items():
        df[col] = hourly[f"{var}_previous_day{lead_days}"]
    return df.set_index("Date").dropna(how="all")


def fetch(start: str, end: str, lead_days: int, model: str | None) -> pd.DataFrame:
    hourly = ",".join(f"{v}_previous_day{lead_days}" for v in VARS.values())
    params = {"latitude": NEWARK[0], "longitude": NEWARK[1], "hourly": hourly,
              "start_date": start, "end_date": end, "temperature_unit": "fahrenheit",
              "timezone": "America/New_York"}
    if model:
        params["models"] = model
    url = f"{URL}?{urllib.parse.urlencode(params)}"
    print(f"GET {url}")
    with urllib.request.urlopen(url, timeout=60) as r:
        return parse_response(json.load(r), lead_days)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", help="YYYY-MM-DD (default: 40 days before the end of the load data)")
    ap.add_argument("--end", help="YYYY-MM-DD (default: last day of the load data)")
    ap.add_argument("--lead", type=int, default=1, help="forecast lead in days, 1-7 (default 1)")
    ap.add_argument("--model", help="optional weather model, e.g. gfs_seamless or ecmwf_ifs025")
    args = ap.parse_args()

    if not (args.start and args.end):
        from src import data_loaders as dl
        last = dl.load_target("Res").index.max().normalize()
        args.end = args.end or str(last.date())
        args.start = args.start or str((last - pd.Timedelta(days=40)).date())

    df = fetch(args.start, args.end, args.lead, args.model)
    config.FORECAST_WEATHER_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.FORECAST_WEATHER_FILE)
    print(f"Saved {len(df)} hourly rows ({df.index.min()} to {df.index.max()}) to {config.FORECAST_WEATHER_FILE}")


if __name__ == "__main__":
    main()
