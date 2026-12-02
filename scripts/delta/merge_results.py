"""Combine per-class LSTM results from the Delta job array into results/lstm_scores.csv."""

from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[2] / "results"
files = sorted(RESULTS.glob("lstm_*_scores.csv"))
merged = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
merged.to_csv(RESULTS / "lstm_scores.csv", index=False)
print(f"Merged {len(files)} files, {len(merged)} rows -> results/lstm_scores.csv")
print(merged[merged["features"] == "wx_cal"].groupby(["rate", "method"])[["wape", "peak_wape"]].mean().round(2))
