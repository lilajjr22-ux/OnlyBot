"""
Run:  pip install streamlit plotly pandas numpy requests
      streamlit run dashboard.py        (keep kalshi_btc15_bot.py in the same folder)
"""
import os, math, requests
import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from compare import compare_all, make_rows
from sweep import sweep, grid, count
from risk import size_contracts
from kalshi_btc15_bot import (fetch_coinbase, fetch_binance, cached_prices, stack_windows, synthetic, add_features, build_windows, attach_market,
                              run_backtest, metrics, model_prob, kalshi_fee)

st.set_page_config(page_title="Kalshi BTC-15m Lab", layout="wide")
import plotly.io as pio
pio.templates["kal"] = go.layout.Template(layout=dict(
    paper_bgcolor="#000", plot_bgcolor="#000", font=dict(color="#c9cdd2", family="Space Grotesk, sans-serif"),
    colorway=["#00d4aa", "#e6e6e6", "#7a7f87", "#c9a227"], xaxis=dict(gridcolor="#1a1a1a"), yaxis=dict(gridcolor="#1a1a1a")))
pio.templates.default = "kal"
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&display=swap');
html, body, .stApp, [class*="css"] {font-family:'Space Grotesk',sans-serif;}
.stApp, [data-testid="stHeader"] {background:#000;}
[data-testid="stSidebar"] {background:#080808; border-right:1px solid #1c1c1c;}
h1 {font-weight:700; letter-spacing:.16em; text-transform:uppercase; font-size:1.5rem !important;
    border-bottom:1px solid #00d4aa; padding-bottom:.6rem;}
h2, h3 {font-weight:500; letter-spacing:.08em; text-transform:uppercase; font-size:.95rem !important; color:#9aa0a6;}
[data-testid="stMetric"] {background:#0b0b0b; border:1px solid #1c1c1c; border-radius:8px; padding:10px 14px;}
[data-testid="stMetricLabel"] {color:#8a8f98; letter-spacing:.06em; text-transform:uppercase; font-size:.7rem;}
.stProgress > div > div > div > div {background-color:#00d4aa;}
button[kind="primary"] {background:#00d4aa; color:#000; border:0; font-weight:700; letter-spacing:.06em;}
.stTabs [data-baseweb="tab-highlight"] {background:#00d4aa;}
.stTabs [aria-selected="true"] {color:#00d4aa;}
</style>""", unsafe_allow_html=True)
st.title("Kalshi BTC 15-min Strategy Lab")
if "pending" in st.session_state:                       # set by Auto-Refine, applied before sliders exist
    for _k, _v in st.session_state.pop("pending").items():
        st.session_state[_k] = _v

# ------------------------------------------------------------------ sidebar
sb = st.sidebar
src = sb.radio("Price data", ["Coinbase (live fetch)", "Binance (adds order flow)", "Synthetic (offline test)"])
days = sb.slider("Days of history", 14, 180, 60)
kfile = sb.file_uploader("Kalshi entry prices CSV (window_start, yes_ask, no_ask)", type="csv")
sb.header("Strategy")
win_lo, win_hi = sb.slider("Trade only between minute", 3, 12, (6, 8), key="win",
                           help="The bot looks for a trade at each minute from the first to the last number, takes at most ONE trade per market, "
                                "and is completely done with that market after the last minute.")
entry = win_lo
k_mr = sb.slider("Bollinger mean-reversion k", 0.0, 0.15, 0.03, 0.005, key="k_mr")
min_edge = sb.slider("Min edge after fees", 0.01, 0.15, 0.03, 0.005, key="min_edge")
bw_cap = sb.slider("Skip if BB-bandwidth pct >", 0.5, 1.0, 0.97, 0.01, key="bw_cap")
sb.header("Quant extras")
k_of = sb.slider("Order-flow weight (std-devs)", 0.0, 1.0, 0.0, 0.05, key="k_of", help="Needs the Binance source")
tail = sb.slider("Fat-tail blend", 0.0, 1.0, 0.0, 0.25, key="tail")
lam = sb.slider("Trust in model vs market", 0.1, 1.0, 1.0, 0.05, key="lam", help="Below 1 shrinks the model toward Kalshi's own price")
fast = sb.slider("Fast-vol blend", 0.0, 1.0, 0.0, 0.25, key="fast")
kelly = sb.slider("Kelly fraction", 0.05, 1.0, 0.25, 0.05)
bankroll = sb.number_input("Bankroll ($)", 1.0, 1e6, 1000.0, 1.0, format="%.2f")
if bankroll < 20:
    sb.warning("Tiny account: whole-contract rounding and Kalshi's minimum 1-2 cent fee distort sizing. "
               "Results at this size are noisy and fee-heavy.")
tiny = sb.checkbox("Tiny-account mode (buy 1 contract when the bot sees an edge)", value=bankroll < 5,
                   help="Deliberately risks more than Kelly sizing allows, because Kelly can't size below one contract.") if bankroll < 20 else False
sb.header("Risk management")
max_frac = sb.slider("Max stake per trade (% of bankroll)", 1.0, 10.0, 5.0, 0.5) / 100
daily_stop = sb.slider("Stop for the day after losing (%)", 3.0, 30.0, 10.0, 1.0) / 100
dd_halve = sb.slider("Halve size at drawdown (%)", 5.0, 40.0, 20.0, 1.0) / 100
dd_halt = sb.slider("Halt at drawdown (%)", 15.0, 70.0, 40.0, 1.0) / 100
RISK = dict(tiny=tiny, max_frac=max_frac, daily_stop=daily_stop, dd_halve=dd_halve, dd_halt=dd_halt)

@st.cache_data(show_spinner="Loading price data...", ttl=3600)
def load(src, days):
    raw = synthetic(days) if src.startswith("Synth") else cached_prices("binance" if src.startswith("Binance") else "coinbase", days)
    return add_features(raw)

@st.cache_data(show_spinner="Reading Kalshi file...")
def read_kal(kal_bytes):                                   # parsed once, reused for every entry minute
    import io
    kal = pd.read_csv(io.BytesIO(kal_bytes), parse_dates=["window_start"]).set_index("window_start")
    kal.index = pd.to_datetime(kal.index, utc=True)
    return kal

@st.cache_data(show_spinner=False)
def windows(src, days, entry, kal_bytes):
    df = load(src, days)
    kal = read_kal(kal_bytes) if kal_bytes is not None else None
    if kal is not None and "minute" in kal.columns:
        kal = kal[kal["minute"] == entry]
    w = attach_market(build_windows(df, entry), kalshi=kal)
    if kal is not None and "result" in kal.columns and len(w):       # use Kalshi's real settlement outcome
        res = kal["result"].reindex(w["ts"]).values
        w = w[~pd.isna(res)].reset_index(drop=True)
        w["win_yes"] = res[~pd.isna(res)].astype(float) > 0.5
    return w

kal_bytes = kfile.getvalue() if kfile else None

def build_with_progress(entries, label="Building windows"):
    bar, out = st.progress(0.0, text=label), {}
    for i, e in enumerate(entries):
        bar.progress(i / len(entries), text=f"{label}: entry minute {e} ({i + 1}/{len(entries)})")
        out[e] = windows(src, days, e, kal_bytes)
    bar.progress(1.0, text=f"{label}: done"); bar.empty()
    return out
real = kal_bytes is not None
if not real:
    st.warning("Market prices are a PROXY (simulated). Profit here is NOT evidence of a real edge. "
               "Upload real Kalshi prices to validate.")

def curves(t):
    eq = pd.Series(t["bankroll"].values, index=t["ts"])
    dd = (eq.cummax() - eq) / eq.cummax() * 100
    return eq, dd

tab1, tab2, tab4, tab3 = st.tabs(["Backtest", "Auto-Refine (guarded)", "Compare ideas", "Live signal"])

# ------------------------------------------------------------------ backtest
with tab1:
    w = stack_windows(build_with_progress(list(range(win_lo, win_hi + 1))))
    t, ex = run_backtest(w, k_mr=k_mr, min_edge=min_edge, kelly=kelly, bw_cap=bw_cap, bankroll=bankroll,
                         k_of=k_of, tail=tail, lam=lam, fast=fast, **RISK)
    m = metrics(t, bankroll)
    if m["trades"] == 0:
        st.info("No trades with these settings. Lower the minimum edge.")
    else:
        if ex.get("halted"):
            st.error("Risk halt triggered: drawdown hit the halt level and trading stopped for the rest of this test.")
        c = st.columns(6)
        for col, (lab, key) in zip(c, [("Trades", "trades"), ("Win rate", "win_rate"), ("Return %", "ret_pct"),
                                       ("Max DD %", "max_dd_pct"), ("Per-trade Sharpe", "per_trade_sharpe"),
                                       ("t-stat", "t_stat")]):
            col.metric(lab, m[key])
        st.caption(f"Model Brier score {ex['brier']:.4f} (0.25 = coin flip, lower is better). "
                   "t-stat above ~2 is the minimum bar; this is in-sample, so treat it as optimistic.")
        eq, dd = curves(t)
        f1 = go.Figure(go.Scatter(x=eq.index, y=eq.values, name="Bankroll"))
        f1.update_layout(title="Equity curve", height=320, margin=dict(t=40, b=10))
        st.plotly_chart(f1, width="stretch", theme=None)
        a, b = st.columns(2)
        f2 = go.Figure(go.Scatter(x=dd.index, y=-dd.values, fill="tozeroy", name="Drawdown %"))
        f2.update_layout(title="Drawdown %", height=280, margin=dict(t=40, b=10))
        a.plotly_chart(f2, width="stretch", theme=None)
        f3 = go.Figure(go.Histogram(x=t["pnl"], nbinsx=50))
        f3.update_layout(title="PnL per trade ($)", height=280, margin=dict(t=40, b=10))
        b.plotly_chart(f3, width="stretch", theme=None)
        if t["minute"].notna().any():
            bym = t.groupby("minute")["pnl"].agg(["sum", "count"])
            fh = go.Figure(go.Bar(x=bym.index, y=bym["sum"], text=bym["count"].astype(str) + " trades", textposition="outside"))
            fh.update_layout(title="PnL by entry minute (descriptive only: do not cherry-pick minutes from this)",
                             height=280, margin=dict(t=40, b=10), xaxis=dict(dtick=1))
            st.plotly_chart(fh, width="stretch", theme=None)
        with st.expander("Trade log"):
            st.dataframe(t.round({"ask":4,"edge":4,"pnl":2,"bankroll":2}), width="stretch")

# ------------------------------------------------------------------ auto-refine
def evaluate(w, p, bankroll, kelly):
    return metrics(run_backtest(w, k_mr=p["k_mr"], min_edge=p["min_edge"], bw_cap=p["bw_cap"],
                                k_of=p["k_of"], tail=p["tail"], lam=p["lam"], fast=p["fast"],
                                kelly=kelly, bankroll=bankroll, **RISK)[0], bankroll)

with tab2:
    st.markdown(
        "Tests **every practical combination** of the settings below. Data is split by time: **60% train**, "
        "**20% validation** (a candidate must be positive on BOTH), **20% holdout** (the single winner is tested once). "
        "Validated = holdout PnL > 0, t-stat >= 2 and >= 50 trades. A passing candidate sets the sidebar sliders.")
    multi = (not real) or (b"minute" in kal_bytes[:200])
    entries = list(range(3, 13)) if multi else [entry]
    G = grid(src.startswith("Binance"))
    total = count(entries, G)
    st.caption(f"{total:,} combinations: entry minute x {', '.join(f'{k} {v}' for k, v in G.items())}")
    if "peeks" not in st.session_state:
        st.session_state.peeks = 0
    if st.button("Run auto-refine", type="primary"):
        data = build_with_progress(entries)
        bar = st.progress(0.0, text="Testing combinations")
        lb = sweep(data, entries, G, lambda f, done, tot: bar.progress(f, text=f"Testing combinations: {done:,} / {tot:,}"))
        bar.progress(1.0, text=f"Tested {total:,} combinations"); bar.empty()
        res = dict(lb=lb.head(15), best=None, real=real, total=total)
        best = lb.iloc[0]
        if best["robust"] > 0:
            p = best[["entry", "k_mr", "min_edge", "bw_cap", "k_of", "tail", "lam", "fast"]].to_dict(); p["entry"] = int(p["entry"])
            wp = data[p["entry"]]; ho = wp.iloc[int(len(wp) * .8):]
            st.session_state.peeks += 1
            mh = evaluate(ho, p, bankroll, kelly)
            res.update(best=p, mh=mh, passed=mh.get("trades", 0) >= 50 and mh.get("total_pnl", 0) > 0 and mh.get("t_stat", 0) >= 2)
            st.session_state.pending = {**{k: v for k, v in p.items() if k != "entry"}, "win": (p["entry"], p["entry"])}
        st.session_state.refine = res
        st.rerun()

    res = st.session_state.get("refine")
    if res:
        st.subheader("Leaderboard (train + validation only)")
        st.dataframe(res["lb"].round(3), width="stretch")
        st.caption(f"With {res['total']:,} combinations, luck alone can produce a best score near "
                   f"t = {math.sqrt(2 * math.log(res['total'])):.1f}. Only the untouched holdout below is trustworthy.")
        if res["best"] is None:
            st.error("No combination was positive on both train and validation. No edge found, so the sliders were left alone.")
        else:
            st.success("Sidebar sliders set to: " + ", ".join(f"{k}={v}" for k, v in res["best"].items()))
            st.subheader("Holdout test (unseen data)")
            st.write(res["mh"])
            if res["passed"] and res["real"]:
                st.success("VALIDATED on real Kalshi prices. Next step: paper trade for several weeks before risking money.")
            elif res["passed"]:
                st.warning("Passed the holdout, but on PROXY prices, so it proves nothing about Kalshi.")
            else:
                st.error("FAILED holdout. Settings are loaded so you can inspect them, but the edge did not survive. Do not trade it.")
            st.caption(f"Holdout peeks this session: {st.session_state.peeks}. Repeated peeks weaken a pass.")

# ------------------------------------------------------------------ compare ideas
with tab4:
    st.markdown("Runs four versions on identical windows with the **same fixed stake**, using your sidebar settings: "
                "**A** edge-filtered, hold to expiry (current bot) | **B** bet every market, hold | "
                "**C** edge-filtered + early exit | **D** every market + early exit. "
                "Early exit sells when the bid beats the model's value of holding. Needs the real Kalshi history file.")
    if not (real and b"minute" in kal_bytes[:200]):
        st.info("Upload kalshi_history.csv (from fetch_kalshi_history.py) in the sidebar to use this tab.")
    else:
        c1, c2 = st.columns(2)
        stake = c1.slider("Stake per trade (% of bankroll)", 0.5, 5.0, 2.0, 0.5) / 100
        xm = c2.slider("Exit margin (higher = exit less often)", 0.0, 0.10, 0.0, 0.01)
        if st.button("Run comparison", type="primary"):
            with st.spinner("Running 4 backtests..."):
                wm = build_with_progress(list(range(3, 13)))
                wm = {m: w for m, w in wm.items() if len(w)}
                P = dict(k_mr=k_mr, min_edge=min_edge, bw_cap=bw_cap, k_of=k_of, tail=tail, lam=lam, fast=fast, **RISK)
                tbl, res = compare_all(make_rows(wm), entry, P, xm, stake, bankroll)
            st.dataframe(tbl, width="stretch")
            st.caption("last30 = the most recent 30% of trades. A strategy only deserves trust if total PnL is positive, "
                       "t-stat is above ~2, AND last30 is also positive.")
            fig = go.Figure()
            for name, t in res.items():
                if len(t):
                    fig.add_trace(go.Scatter(x=t["ts"], y=t["bankroll"], name=name))
            fig.update_layout(title="Equity curves", height=380, margin=dict(t=40, b=10))
            st.plotly_chart(fig, width="stretch", theme=None)

# ------------------------------------------------------------------ live signal (real Kalshi prices)
KALSHI = "https://external-api.kalshi.com/trade-api/v2"      # public market data, no API key needed
LOG = "kalshi_log.csv"

def ask(m, side):
    v = m.get(f"{side}_ask_dollars")
    if v not in (None, ""):
        return float(v)
    c = m.get(f"{side}_ask")
    return None if c in (None, "") else float(c) / 100

def open_market():
    r = requests.get(f"{KALSHI}/markets", params=dict(series_ticker="KXBTC15M", status="open", limit=10), timeout=10)
    r.raise_for_status()
    now = pd.Timestamp.now(tz="UTC")
    ms = [m for m in r.json().get("markets", []) if pd.Timestamp(m["close_time"]) > now]
    return min(ms, key=lambda m: pd.Timestamp(m["close_time"])) if ms else None

def log_snapshot(ws, ya, na):
    seen = st.session_state.setdefault("logged", set(pd.read_csv(LOG)["window_start"]) if os.path.exists(LOG) else set())
    key = ws.isoformat()
    if key in seen:
        return False
    pd.DataFrame([dict(window_start=key, yes_ask=ya, no_ask=na)]).to_csv(LOG, mode="a", header=not os.path.exists(LOG), index=False)
    seen.add(key)
    return True

with tab3:
    st.caption("Reads the live KXBTC15M market from Kalshi (public data, no login) and compares it to the model. "
               "Kalshi's cached prices can lag by a few seconds. This tool does NOT place orders.")
    auto = st.checkbox("Auto-refresh every 5 seconds", value=False)
    save = st.checkbox(f"Save one entry-time snapshot per window to {LOG} (builds a real backtest file)", value=False)

    @st.fragment(run_every=5 if auto else None)
    def live_panel():
        try:
            m = open_market()
            if m is None:
                st.info("No open BTC 15-min market right now (maintenance window or between markets).")
                return
            close = pd.Timestamp(m["close_time"]); ws = close - pd.Timedelta(minutes=15)
            ya, na = ask(m, "yes"), ask(m, "no")
            d = add_features(fetch_binance(days=0.15) if src.startswith("Binance") else fetch_coinbase(days=0.15))                 # ~3.5 hours of 1-min candles
            spot, cl = d.iloc[-1]["close"], d.iloc[-2]
            K = float(m["floor_strike"]) if m.get("floor_strike") not in (None, "") else float(d.loc[ws, "open"])
            now = pd.Timestamp.now(tz="UTC")
            mins_left = (close - now).total_seconds() / 60
            tau = max(mins_left - 0.5, 0.1)          # Kalshi settles on the AVERAGE of the final minute's prices
            sg = cl.sigma ** (1 - fast) * cl.sigma_fast ** fast
            p = model_prob(spot, K, sg, tau, cl.bb_z, k_mr, cl.ofi5, k_of, tail)
            if ya is not None and na is not None:
                mid = (ya + 1 - na) / 2
                p = mid + lam * (p - mid)
            fee = lambda q: 0.07 * q * (1 - q)
            ey = None if ya is None else p - ya - fee(ya)
            en = None if na is None else (1 - p) - na - fee(na)
            c = st.columns(5)
            c[0].metric("Kalshi target", f"{K:,.2f}"); c[1].metric("BTC spot (Coinbase)", f"{spot:,.2f}")
            c[2].metric("Minutes left", f"{mins_left:.1f}"); c[3].metric("Model P(YES)", f"{p:.3f}")
            c[4].metric("Window", ws.strftime("%H:%M UTC"))
            c = st.columns(4)
            c[0].metric("YES ask", "n/a" if ya is None else f"{ya:.2f}"); c[1].metric("NO ask", "n/a" if na is None else f"{na:.2f}")
            c[2].metric("YES edge after fees", "n/a" if ey is None else f"{ey:+.3f}")
            c[3].metric("NO edge after fees", "n/a" if en is None else f"{en:+.3f}")
            best = max([x for x in (("YES", ey), ("NO", en)) if x[1] is not None], key=lambda x: x[1], default=None)
            minute_now = 15 - mins_left
            if minute_now < win_lo:
                st.info(f"WAITING: the bot starts looking at minute {win_lo}. Now at minute {minute_now:.1f}.")
            elif minute_now > win_hi:
                st.warning(f"DONE: the trading window for this market closed at minute {win_hi}. No new trades until the next market.")
            elif best and best[1] >= min_edge:
                q, a = (p, ya) if best[0] == "YES" else (1 - p, na)
                n, fr = size_contracts(bankroll, q, a, kelly, max_frac, 200, 300, 1.0, 1.0, True, tiny)
                st.success(f"BUY {best[0]}: model edge {best[1]:+.3f} per $1 contract after fees.")
                if n:
                    cost, fee_t = n * a, kalshi_fee(n, a)
                    c = st.columns(5)
                    c[0].metric("Bet size", f"${cost:.2f}"); c[1].metric("Contracts", f"{n}")
                    c[2].metric("% of bankroll", f"{100 * cost / bankroll:.1f}%")
                    c[3].metric("Max loss", f"-${cost + fee_t:.2f}"); c[4].metric("Max win", f"+${n * (1 - a) - fee_t:.2f}")
                    st.caption(f"Sized from a ${bankroll:,.2f} bankroll (change it in the sidebar): fractional Kelly on the fee-adjusted price, "
                               f"cut by a confidence haircut and capped at {100 * max_frac:.1f}% per trade. "
                               f"Buy {n} {best[0]} contract{'s' if n != 1 else ''} at {a:.2f} or better.")
                else:
                    st.warning("Edge exists but is too thin after the confidence haircut (or bankroll too small) to size a bet. Skip it.")
            else:
                st.warning("NO TRADE: no side clears your minimum edge after fees.")
            if save and ya is not None and na is not None and (15 - mins_left) >= entry:
                if log_snapshot(ws, ya, na):
                    st.caption(f"Saved snapshot for window {ws.isoformat()} to {LOG}.")
        except Exception as e:
            st.error(f"Could not load live data: {e}")

    live_panel()
