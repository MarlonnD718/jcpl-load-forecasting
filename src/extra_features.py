"""Monthly / quarterly / annual predictors (customers, economy, generation) with release delays.

Each series is shifted forward by an assumed publication delay, so an hour in month M
only sees values that were already published at the start of month M. That makes them
"frozen at the forecast origin" for a month-ahead forecast, with no look-ahead.

Release delays are estimates of typical publication timing, not audited release dates:
  EIA customer counts and generation (monthly): 2 months
  BLS employment (monthly): 2 months
  BLS CPI 1-month % change (monthly): 1 month
  BEA quarterly personal income: 6 months after the quarter starts (about 3 after it ends)
  FRED annual population (year Y): usable from January of Y+1 (12 months)
"""

from pathlib import Path

import pandas as pd

from . import config

X_DIR = config.DATA_DIR / "Predict With - X"
ENERGY_DIR = X_DIR / "Energy"
ECON_DIR = X_DIR / "Economic"

CUSTOMER_COLS = ["customers"]
GENERATION_COLS = ["gen_solar_small", "gen_solar_utility", "gen_wind", "gen_biomass"]
ECONOMIC_COLS = ["employment", "cpi_change", "personal_income", "population"]


def _eia_monthly(path: Path, name: str) -> pd.Series:
    """EIA browser export: 4 header lines, then 'Month,value' rows like 'Jun 2025,49.27'."""
    d = pd.read_csv(path, skiprows=4)
    d.columns = ["Month", name]
    d["Month"] = pd.to_datetime(d["Month"], format="%b %Y")
    return d.set_index("Month")[name].astype(float).sort_index()


def _bls_monthly(path: Path, name: str) -> pd.Series:
    """BLS SeriesReport: a 'Year' header row, then Year + Jan..Dec columns."""
    raw = pd.read_excel(path, header=None)
    start = raw.index[raw[0].astype(str).str.strip() == "Year"][0]
    d = raw.iloc[start + 1:, :13].copy()
    d.columns = ["Year"] + list(range(1, 13))
    d = d.melt(id_vars="Year", var_name="m", value_name=name).dropna()
    d["Month"] = pd.to_datetime(dict(year=d["Year"].astype(int), month=d["m"].astype(int), day=1))
    return d.set_index("Month")[name].astype(float).sort_index()


def _shift_months(s: pd.Series, months: int) -> pd.Series:
    """Move each value to the month it becomes available."""
    s = s.copy()
    s.index = s.index + pd.DateOffset(months=months)
    return s


def load_customers() -> pd.DataFrame:
    s = _eia_monthly(ENERGY_DIR / "Number_of_customer_accounts_monthly.csv", "customers")
    return _shift_months(s, 2).to_frame()


def load_generation() -> pd.DataFrame:
    files = {
        "gen_solar_small": "Net_generation_for_small-scale_solar_photovoltaic_monthly.csv",
        "gen_solar_utility": "Net_generation_for_utility-scale_photovoltaic_monthly.csv",
        "gen_wind": "Net_generation_for_wind_monthly.csv",
        "gen_biomass": "Net_generation_for_biomass_monthly.csv",
    }
    cols = [_shift_months(_eia_monthly(ENERGY_DIR / f, name), 2) for name, f in files.items()]
    return pd.concat(cols, axis=1)


def load_economic() -> pd.DataFrame:
    emp = _shift_months(_bls_monthly(next((ECON_DIR / "Employment").glob("*.xlsx")), "employment"), 2)
    cpi = _shift_months(_bls_monthly(next((ECON_DIR / "CPI").glob("*.xlsx")), "cpi_change"), 1)

    q = pd.read_csv(ECON_DIR / "Quarterly personal income" / "SQINC4_NJ_1948_2024.csv",
                    encoding="latin-1", on_bad_lines="skip")
    row = q[(q["GeoName"] == "New Jersey") & (q["LineCode"] == 10)].iloc[0]
    qcols = [c for c in q.columns if ":Q" in str(c)]
    inc = pd.to_numeric(row[qcols], errors="coerce")
    inc.index = pd.PeriodIndex([c.replace(":", "") for c in qcols], freq="Q").to_timestamp()
    inc = _shift_months(inc.rename("personal_income").dropna(), 6)

    pop = pd.read_excel(ECON_DIR / "Resident Population in New Jersey" / "NJPOP.xls", skiprows=10)
    pop.columns = ["date", "population"]
    pop["date"] = pd.to_datetime(pop["date"])
    pop = _shift_months(pop.set_index("date")["population"].astype(float), 12)

    return pd.concat([emp, cpi, inc, pop], axis=1)


def to_hourly(monthly: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Give every hour the latest value available at the start of its month."""
    monthly = monthly.groupby(level=0).last().sort_index().ffill()
    month_start = index.to_period("M").to_timestamp()
    months = month_start.unique()
    per_month = monthly.reindex(monthly.index.union(months)).ffill().reindex(months)
    out = per_month.reindex(month_start)
    out.index = index
    return out


def load_group(group: str, index: pd.DatetimeIndex) -> pd.DataFrame:
    loader = {"customers": load_customers, "generation": load_generation, "economic": load_economic}[group]
    return to_hourly(loader(), index)
