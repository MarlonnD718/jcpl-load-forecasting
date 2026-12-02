# Teammate's 100-epoch LSTM benchmark: all 11 rate classes (NCSA Delta)

Script: `newark_load_recent_history.py benchmark --epochs 100 --patience 100`, unchanged.
Res ran alone (see `../delta_res_100epoch/`). The other 10 classes ran in one `cpu-interactive` job
(20 CPUs, 2 threads each, about 23 minutes) on December 1, 2026.

`all_classes_wape_summary.csv`: WAPE (%) per class, lower is better, rounded to 0.1.
"scenario" = weather guessed from month/hour averages (realistic for month-ahead). "observed" = true weather (optimistic).

| | Baseline | Weather only (scenario) | Multivariate (scenario) | Multi + recent load (scenario) |
|---|---|---|---|---|
| Mean of 11 classes | 29.1 | 23.6 | 9.2 | 11.2 |
| Classes that beat baseline | - | 7 of 11 | 9 of 11 | 11 of 11 |

Notes
- One test month (744 hours) and one training run per class, so single-class numbers are noisy (GPI swings 4.7% to 24.2%).
- Recent load does not help on average when weather is guessed; it hurts GPI.
- Most LSTMs under-forecast the top 10% of hours.
- Not directly comparable to the 12-month gradient-boosting backtest in the other repo.
