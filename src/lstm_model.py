"""LSTM (recurrent neural network) for month-ahead load, plugged into src/backtest.py.

Matches the team's Week 9 design so results are comparable:
  - input: the last 48 hours of features (weather + calendar), no past load
  - one LSTM layer, 32 hidden units, linear output, Adam lr 1e-3
  - features and target scaled with training-only statistics
  - early stopping on the last 8 weeks of training data, max 15 epochs, batch 512
    (Week 9 ran 100 epochs; its median best epoch was 20 - capped here for CPU time)
Additions:
  - peak-weighted MSE: hours above the training 90th percentile count PEAK_WEIGHT times more
  - weather scenarios: the trained net is run once per past-year weather scenario and averaged

Usage (needs PyTorch: pip install torch):
  python -m src.lstm_model                  # Residential, 12 monthly origins, plain + peak-weighted
  python -m src.lstm_model --classes Res GTI --origins 2024-05
"""

import argparse
import random

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import backtest as B

LOOKBACK = 48
FEATURES = B.WEATHER + ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos", "holiday"]


def cyclic(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    for col, period in (("hour", 24), ("dow", 7), ("doy", 365.25)):
        d[f"{col}_sin"] = np.sin(2 * np.pi * d[col] / period)
        d[f"{col}_cos"] = np.cos(2 * np.pi * d[col] / period)
    return d


class Net(nn.Module):
    def __init__(self, n_in, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


def windows(X: np.ndarray, ends: np.ndarray) -> np.ndarray:
    idx = ends[:, None] + np.arange(-LOOKBACK + 1, 1)[None, :]
    return X[idx]


def contiguous_ends(index: pd.DatetimeIndex, start: int = LOOKBACK - 1) -> np.ndarray:
    """Positions whose previous 47 hours are all present (no gaps, e.g. the COVID cut)."""
    gaps = np.r_[0, (index[1:] - index[:-1] != pd.Timedelta(hours=1)).astype(int)]
    seg = np.cumsum(gaps)
    pos = np.arange(len(index))
    ok = (pos >= start) & (seg == np.r_[np.full(LOOKBACK - 1, -1), seg[:-LOOKBACK + 1]])
    return pos[ok]


def train_lstm(train: pd.DataFrame, peak=False, epochs=15, patience=4, seed=42, verbose=False):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    d = cyclic(train).dropna(subset=FEATURES + ["load_mw"])
    mu, sd = d[FEATURES].mean(), d[FEATURES].std().replace(0, 1)
    ymu, ysd = d["load_mw"].mean(), d["load_mw"].std()
    X = ((d[FEATURES] - mu) / sd).to_numpy(np.float32)
    y = ((d["load_mw"] - ymu) / ysd).to_numpy(np.float32)
    w = B.peak_weights(d["load_mw"]).astype(np.float32) if peak else np.ones(len(d), np.float32)

    ends = contiguous_ends(d.index)
    cut = d.index[-1] - pd.Timedelta(weeks=8)
    tr, va = ends[d.index[ends] <= cut], ends[d.index[ends] > cut]
    Xva, yva, wva = torch.tensor(windows(X, va)), torch.tensor(y[va]), torch.tensor(w[va])

    net = Net(len(FEATURES))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    best, best_state, stale = np.inf, None, 0
    for ep in range(epochs):
        net.train()
        for b in np.array_split(np.random.permutation(tr), max(1, len(tr) // 512)):
            xb, yb, wb = torch.tensor(windows(X, b)), torch.tensor(y[b]), torch.tensor(w[b])
            loss = (wb * (net(xb) - yb) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = float((wva * (net(Xva) - yva) ** 2).mean())
        if verbose:
            print(f"  epoch {ep + 1}: val {vl:.4f}")
        if vl < best - 1e-4:
            best, best_state, stale, best_ep = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0, ep + 1
        else:
            stale += 1
            if stale >= patience:
                break
    net.load_state_dict(best_state)
    return dict(net=net, mu=mu, sd=sd, ymu=ymu, ysd=ysd, best_epoch=best_ep)


def predict_lstm(m: dict, history: pd.DataFrame, test: pd.DataFrame, frame: pd.DataFrame) -> np.ndarray:
    """Predict test hours. The 47 hours before the month use known (observed) inputs."""
    t = test.copy()
    t[B.WEATHER] = frame[B.WEATHER].to_numpy()
    full = cyclic(pd.concat([history.iloc[-(LOOKBACK - 1):], t]))
    full[FEATURES] = full[FEATURES].interpolate(limit_direction="both")
    X = ((full[FEATURES] - m["mu"]) / m["sd"]).to_numpy(np.float32)
    ends = np.arange(LOOKBACK - 1, len(full))
    with torch.no_grad():
        p = m["net"](torch.tensor(windows(X, ends))).numpy()
    return p * m["ysd"] + m["ymu"]


def extra_methods(weather_modes=("scenarios",), epochs=15, patience=4, seeds=(42,)):
    """Hook for backtest.run(): yields (method, features, weather, predictions).

    With several seeds, each seed is reported separately (features 'wx_cal_seedN') and
    their average is reported as an ensemble (features 'wx_cal')."""
    def fn(rc, df, train, test, frames):
        for peak in (False, True):
            name = "lstm_peak" if peak else "lstm"
            per_seed = {w: [] for w in weather_modes}
            for seed in seeds:
                m = train_lstm(train, peak=peak, epochs=epochs, patience=patience, seed=seed)
                print(f"  [{rc} {test.index[0]:%Y-%m}] {name} seed {seed} best epoch {m['best_epoch']}", flush=True)
                for w in weather_modes:
                    p = np.mean([predict_lstm(m, train, test, f) for f in frames[w]], axis=0)
                    per_seed[w].append(p)
                    if len(seeds) > 1:
                        yield name, f"wx_cal_seed{seed}", w, p
            for w in weather_modes:
                yield name, "wx_cal", w, np.mean(per_seed[w], axis=0)
    return fn


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classes", nargs="+", default=["Res"])
    ap.add_argument("--origins", nargs="+", help="YYYY-MM (default: the 12 backtest months)")
    ap.add_argument("--out", default="lstm")
    ap.add_argument("--epochs", type=int, default=15, help="max epochs (Week 9 used 100)")
    ap.add_argument("--patience", type=int, default=4, help="early-stopping patience")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42], help="several seeds = ensemble")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    origins = pd.to_datetime(a.origins) if a.origins else B.ORIGINS
    res = B.run(a.classes, [], ["scenarios"], [], origins=origins,
                extra=extra_methods(epochs=a.epochs, patience=a.patience, seeds=tuple(a.seeds)),
                out_name=a.out)
    print(B.summarize(res).to_string())


if __name__ == "__main__":
    main()
