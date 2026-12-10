"""
Kalshi 15-minute BTC "up/down" bot: Bollinger + vol-model signal and backtester.

HOW THE EDGE IS SUPPOSED TO WORK
  Contract: pays $1 if BTC at window end >= BTC at window start (strike).
  Mid-window we KNOW how far price has moved from the strike and how much time is
  left, so a fair probability is   p = Phi( (ln(S/K) + drift*tau) / (sigma*sqrt(tau)) )
  - sigma  : EWMA realized 1-min vol (the main quant input)
  - drift  : small Bollinger mean-reversion term  -k * z * sigma   (z = BB z-score)
  - filter : skip abnormal volatility regimes (Bollinger bandwidth percentile)
  We buy YES or NO only when  model_prob - ask - fee  >  min_edge.
  Sizing: fractional Kelly, hard-capped.

USAGE
  python kalshi_btc15_bot.py --days 60                 # real Coinbase data, proxy market prices
  python kalshi_btc15_bot.py --synthetic               # offline smoke test
  python kalshi_btc15_bot.py --days 60 --kalshi-csv k.csv   # REAL Kalshi entry prices (recommended)
      k.csv columns: window_start (UTC ISO), yes_ask, no_ask   [prices in 0-1]
  python kalshi_btc15_bot.py --signal                  # live probability for the current window
"""
import argparse, itertools, math, time
import numpy as np
import pandas as pd
from risk import size_contracts, Breaker

# ----------------------------------------------------------------------------- utils
def ncdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def kalshi_fee(contracts, price):
    """Kalshi taker fee: ceil(0.07 * C * P * (1-P)) in cents. Verify against current fee schedule."""
    return math.ceil(0.07 * contracts * price * (1 - price) * 100 - 1e-9) / 100.0

# ----------------------------------------------------------------------------- data
def fetch_coinbase(days=30, product="BTC-USD"):
    import requests
    end = pd.Timestamp.now(tz="UTC").floor("min")
    cur, rows = end - pd.Timedelta(days=days), []
    while cur < end:
        nxt = min(cur + pd.Timedelta(minutes=300), end)
        r = requests.get(
            f"https://api.exchange.coinbase.com/products/{product}/candles",
            params=dict(granularity=60, start=cur.isoformat(), end=nxt.isoformat()), timeout=20)
        r.raise_for_status()
        rows += r.json()
        cur = nxt
        time.sleep(0.35)
    df = pd.DataFrame(rows, columns=["time", "low", "high", "open", "close", "volume"])
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    return df.drop_duplicates("time").sort_values("time").set_index("time")

def fetch_binance(days=30, symbol="BTCUSDT"):
    """1-min candles WITH taker-buy volume (order flow). Falls back to Binance.US if the global API is blocked."""
    import requests
    end = pd.Timestamp.now(tz="UTC").floor("min")
    rows = []
    for base in ("https://api.binance.com", "https://api.binance.us"):
        try:
            rows, cur, stop = [], int((end - pd.Timedelta(days=days)).timestamp() * 1000), int(end.timestamp() * 1000)
            while cur < stop:
                r = requests.get(base + "/api/v3/klines", timeout=20,
                                 params=dict(symbol=symbol, interval="1m", startTime=cur, limit=1000))
                r.raise_for_status(); k = r.json()
                if not k: break
                rows += k; cur = k[-1][0] + 60000
                time.sleep(0.1)
            if rows: print("Order-flow data from", base); break
        except Exception as e:
            print(f"{base} failed: {e}"); rows = []
    if not rows:
        raise RuntimeError("Could not fetch Binance data (blocked in your region?). Use the Coinbase source instead.")
    df = pd.DataFrame(rows).iloc[:, :10]
    df.columns = ["time", "open", "high", "low", "close", "volume", "ct", "qv", "n", "tbv"]
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    df = df.drop_duplicates("time").set_index("time")
    return df[["open", "close", "volume", "tbv"]].astype(float)

def cached_prices(source, days):
    """Keeps price_cache_<source>.pkl next to the scripts and only downloads the part that is missing."""
    import os
    fetch = {"coinbase": fetch_coinbase, "binance": fetch_binance}[source]
    path, now = f"price_cache_{source}.pkl", pd.Timestamp.now(tz="UTC")
    want_start = now - pd.Timedelta(days=days)
    cached = None
    try:
        cached = pd.read_pickle(path) if os.path.exists(path) else None
    except Exception:
        cached = None
    if cached is not None and len(cached) and cached.index[0] <= want_start + pd.Timedelta(hours=1):
        gap = (now - cached.index[-1]).total_seconds() / 86400 + 10 / 1440      # just the new part (+10 min overlap)
        df = pd.concat([cached, fetch(gap)])
        df = df[~df.index.duplicated(keep="last")].sort_index()
    else:
        df = fetch(days)
    df.to_pickle(path)
    return df[df.index >= want_start]

def synthetic(days=60, seed=1):
    rng = np.random.default_rng(seed)
    n = days * 1440
    vol = 0.0006 * np.exp(0.5 * np.cumsum(rng.normal(0, 0.02, n)) * 0.2)   # vol clustering
    r = rng.normal(0, 1, n) * vol
    close = 60000 * np.exp(np.cumsum(r))
    open_ = np.r_[60000, close[:-1]]
    idx = pd.date_range("2026-01-01", periods=n, freq="min", tz="UTC")
    return pd.DataFrame({"open": open_, "close": close}, index=idx)

# ----------------------------------------------------------------------------- features
def add_features(df, bb_n=20, bb_k=2.0, halflife=30):
    c = df["close"]
    df["ret"] = np.log(c).diff()
    df["sigma"] = np.sqrt((df["ret"] ** 2).ewm(halflife=halflife).mean())      # per-minute vol
    df["sigma_fast"] = np.sqrt((df["ret"] ** 2).ewm(halflife=5).mean())          # reacts faster to vol spikes
    if "tbv" in df and "volume" in df:                                           # order-flow imbalance, last 5 min
        signed = 2 * df["tbv"] - df["volume"]                                    # taker buys minus taker sells
        df["ofi5"] = signed.rolling(5).sum() / df["volume"].rolling(5).sum()     # in [-1, +1]
    else:
        df["ofi5"] = 0.0
    ma, sd = c.rolling(bb_n).mean(), c.rolling(bb_n).std()
    df["bb_z"] = (c - ma) / sd                                                  # +-bb_k = band touch
    df["bb_bw"] = (2 * bb_k * sd) / ma                                          # bandwidth
    df["bw_pct"] = df["bb_bw"].rolling(1440).rank(pct=True)                     # regime percentile
    return df

def model_prob(S, K, sigma, tau, bb_z, k_mr, ofi=0.0, k_of=0.0, tail=0.0):
    """P(price at window end >= K) given tau minutes left."""
    if sigma <= 0 or tau <= 0:
        return 1.0 if S >= K else 0.0
    # k_mr is tiny on purpose: shift in std-devs = k_mr*z*sqrt(tau). 0.03 -> ~0.1 sd at a 2-sigma touch
    drift = -k_mr * (0 if np.isnan(bb_z) else bb_z) * sigma
    x = (math.log(S / K) + drift * tau) / (sigma * math.sqrt(tau))
    x += k_of * (0.0 if (ofi is None or np.isnan(ofi)) else ofi)                 # order flow: shift in std-devs
    p_logistic = 1.0 / (1.0 + math.exp(-x * math.pi / math.sqrt(3)))             # fatter tails, same variance
    return (1 - tail) * ncdf(x) + tail * p_logistic

# ----------------------------------------------------------------------------- backtest
def build_windows(df, entry_min):
    """One row per 15-min window: strike, price at entry, features at entry, outcome (vectorized)."""
    t, n = df.index.values, len(df)
    starts = np.where(df.index.minute % 15 == 0)[0]
    starts = starts[starts + 14 < n]
    i = starts[(t[starts + 14] - t[starts]) == np.timedelta64(14, "m")]      # drop windows with data gaps
    j = i + entry_min - 1                                                    # last fully CLOSED candle at decision time
    close, open_ = df["close"].values, df["open"].values
    return pd.DataFrame(dict(ts=df.index[i], K=open_[i], S=close[j], sigma=df["sigma"].values[j],
                             sigf=df["sigma_fast"].values[j], ofi=df["ofi5"].values[j], z=df["bb_z"].values[j],
                             bw=df["bw_pct"].values[j], tau=15 - entry_min, win_yes=close[i + 14] >= open_[i]))

def stack_windows(wm):
    """{minute: windows} -> one table ordered by (window, minute): the bot sees each market minute by minute."""
    parts = []
    for m, w in wm.items():
        if len(w):
            x = w.copy(); x["minute"] = m; parts.append(x)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts).sort_values(["ts", "minute"], kind="stable").reset_index(drop=True)

def attach_market(w, kalshi=None, spread=0.02, vol_mult=1.0, noise_sd=0.15, seed=7):
    """Real Kalshi asks if provided; otherwise a PROXY market (see caveat in README)."""
    if kalshi is not None:
        k = kalshi.reindex(w["ts"])
        w["yes_ask"], w["no_ask"] = k["yes_ask"].values, k["no_ask"].values
        return w.dropna(subset=["yes_ask", "no_ask"]).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    sm = w["sigma"] * vol_mult * np.exp(rng.normal(0, noise_sd, len(w)))
    pm = np.array([ncdf(math.log(s / k) / (v * math.sqrt(t))) if v > 0 else 0.5
                   for s, k, v, t in zip(w.S, w.K, sm, w.tau)])
    w["yes_ask"] = np.clip(pm + spread / 2, 0.01, 0.99)
    w["no_ask"] = np.clip(1 - pm + spread / 2, 0.01, 0.99)
    return w

def run_backtest(w, k_mr=0.03, min_edge=0.03, kelly=0.25, max_frac=0.05, bw_cap=0.97,
                 k_of=0.0, tail=0.0, lam=1.0, fast=0.0,
                 bankroll=1000.0, max_contracts=200, daily_stop=0.10, dd_halve=0.20, dd_halt=0.40, n_eff=300, tiny=False):
    bk, trades, brier = bankroll, [], []
    br = Breaker(bankroll, daily_stop, dd_halve, dd_halt)
    done = set()                                                             # markets already traded: ONE trade per market
    for r in w.itertuples():
        sg = r.sigma ** (1 - fast) * r.sigf ** fast if fast else r.sigma       # blend slow and fast vol
        if not sg > 0:
            continue
        p = model_prob(r.S, r.K, sg, r.tau, r.z, k_mr, r.ofi, k_of, tail)
        mid = (r.yes_ask + 1 - r.no_ask) / 2                                    # market's own probability
        p = mid + lam * (p - mid)                                               # lam<1: shrink toward the market
        brier.append((p - r.win_yes) ** 2)
        scale = br.update(r.ts, bk)                                              # risk circuit breaker
        if np.isnan(r.bw) or r.bw > bw_cap or bk < 0.10 or scale == 0 or r.ts in done:
            continue
        # fee-adjusted edge on each side
        e_yes = p - r.yes_ask - 0.07 * r.yes_ask * (1 - r.yes_ask)
        e_no = (1 - p) - r.no_ask - 0.07 * r.no_ask * (1 - r.no_ask)
        side, edge, ask, q = (("YES", e_yes, r.yes_ask, p) if e_yes >= e_no
                              else ("NO", e_no, r.no_ask, 1 - p))
        if edge < min_edge:
            continue
        n, _ = size_contracts(bk, q, ask, kelly, max_frac, max_contracts, n_eff, 1.0, scale, True, tiny)
        if n < 1:
            continue
        won = r.win_yes if side == "YES" else (not r.win_yes)
        fee = kalshi_fee(n, ask)
        pnl = n * (1 - ask) - fee if won else -n * ask - fee
        bk += pnl
        done.add(r.ts)
        trades.append(dict(ts=r.ts, minute=getattr(r, "minute", None), side=side, ask=ask, n=n, edge=edge, pnl=pnl, won=won, bankroll=bk))
    t = pd.DataFrame(trades)
    return t, dict(brier=float(np.mean(brier)) if brier else np.nan, halted=br.halted)

def metrics(t, start=1000.0):
    if t.empty:
        return dict(trades=0)
    eq = t["bankroll"].values
    dd = (np.maximum.accumulate(eq) - eq) / np.maximum.accumulate(eq)
    per = t["pnl"] / (t["n"] * t["ask"])                                         # return on capital risked
    return dict(trades=len(t), win_rate=round(float(t.won.mean()), 3), total_pnl=round(float(t.pnl.sum()), 2),
                ret_pct=round(float(100 * (eq[-1] / start - 1)), 2), max_dd_pct=round(float(100 * dd.max()), 2),
                avg_edge=round(float(t.edge.mean()), 4), per_trade_sharpe=round(float(per.mean() / (per.std() + 1e-9)), 3),
                t_stat=round(float(per.mean() / (per.std() / math.sqrt(len(per)) + 1e-9)), 2))

# ----------------------------------------------------------------------------- walk-forward
def walk_forward(w, folds=4, train_frac=0.6):
    """Re-tune (k_mr, min_edge) on each train block, evaluate ONLY on the following unseen block."""
    grid = list(itertools.product([0.0, 0.01, 0.03, 0.06], [0.02, 0.03, 0.05, 0.08]))
    n, size = len(w), len(w) // folds
    oos = []
    for f in range(folds):
        blk = w.iloc[f * size:(f + 1) * size if f < folds - 1 else n].reset_index(drop=True)
        cut = int(len(blk) * train_frac)
        tr, te = blk.iloc[:cut], blk.iloc[cut:]
        best = max(grid, key=lambda g: run_backtest(tr, k_mr=g[0], min_edge=g[1])[0]["pnl"].sum()
                   if len(run_backtest(tr, k_mr=g[0], min_edge=g[1])[0]) else -1e9)
        t, _ = run_backtest(te, k_mr=best[0], min_edge=best[1])
        print(f"fold {f+1}: params k_mr={best[0]} min_edge={best[1]} -> OOS {metrics(t)}")
        oos.append(t)
    return pd.concat(oos, ignore_index=True) if oos else pd.DataFrame()

# ----------------------------------------------------------------------------- live signal
def signal_now(k_mr=0.03, min_edge=0.03):
    """Print model fair value for the current window. Compare with live Kalshi asks before ordering."""
    df = add_features(fetch_coinbase(days=2))
    now = pd.Timestamp.now(tz="UTC")
    ws = now.floor("15min")
    K = df.loc[ws, "open"] if ws in df.index else df["open"].iloc[-1]
    last = df.iloc[-2]                                                           # last closed candle
    tau = 15 - (now - ws).total_seconds() / 60
    p = model_prob(last.close, K, last.sigma, tau, last.bb_z, k_mr)
    print(f"strike={K:.2f} spot={last.close:.2f} tau={tau:.1f}m sigma/min={last.sigma:.5f} bb_z={last.bb_z:.2f}")
    print(f"fair P(YES)={p:.3f}.  Buy YES only if ask <= {p - min_edge - 0.07*p*(1-p):.2f};"
          f"  buy NO only if ask <= {(1-p) - min_edge - 0.07*(1-p)*p:.2f}")

# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--entry-min", type=int, default=7, help="minute within window to enter (1-13)")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--kalshi-csv")
    ap.add_argument("--signal", action="store_true")
    a = ap.parse_args()
    if a.signal:
        signal_now()
        raise SystemExit
    df = synthetic(a.days) if a.synthetic else fetch_coinbase(a.days)
    df = add_features(df)
    kal = None
    if a.kalshi_csv:
        kal = pd.read_csv(a.kalshi_csv, parse_dates=["window_start"]).set_index("window_start")
        kal.index = pd.to_datetime(kal.index, utc=True)
    w = attach_market(build_windows(df, a.entry_min), kalshi=kal)
    print(f"{len(w)} windows | market prices: {'REAL Kalshi' if kal is not None else 'PROXY (not real!)'}")
    print("\n== Walk-forward (out-of-sample only) ==")
    oos = walk_forward(w)
    print("\n== Combined OOS ==", metrics(oos))
    print("Model Brier score:", round(run_backtest(w)[1]["brier"], 4), "(0.25 = coin flip, lower is better)")
