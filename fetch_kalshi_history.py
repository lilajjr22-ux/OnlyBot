"""
Download REAL Kalshi KXBTC15M prices for settled markets -> kalshi_history.csv
Usage:  python fetch_kalshi_history.py --days 14
Then upload kalshi_history.csv in the dashboard sidebar. No API key needed (public data).
Columns: window_start, minute, yes_ask, no_ask, result   (result: 1 = settled YES)
"""
import argparse, time
import pandas as pd, requests

BASE, SERIES = "https://external-api.kalshi.com/trade-api/v2", "KXBTC15M"

def get(path, **params):
    for attempt in range(5):
        r = requests.get(BASE + path, params=params, timeout=20)
        if r.status_code == 429:
            time.sleep(2 * (attempt + 1)); continue
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()
    return None

def list_markets(days):
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
    seen = {}
    for path, extra in (("/markets", dict(status="settled")), ("/historical/markets", {})):
        cursor = None
        for _ in range(60):
            try:
                d = get(path, series_ticker=SERIES, limit=1000, cursor=cursor, **extra)
            except Exception as e:
                print(f"  {path}: {e}"); break
            if not d: break
            for m in d.get("markets", []):
                if m.get("result") in ("yes", "no") and pd.Timestamp(m["close_time"]) >= cutoff:
                    seen[m["ticker"]] = m
            cursor = d.get("cursor")
            if not cursor: break
        print(f"{path}: {len(seen)} markets so far")
    return list(seen.values())

def val(obj, key):
    if not obj: return None
    v = obj.get(f"{key}_dollars", obj.get(key))
    if v in (None, ""): return None
    v = float(v)
    return v / 100 if v > 1 else v

def candles(m):
    close = int(pd.Timestamp(m["close_time"]).timestamp()); start = close - 15 * 60
    for path in (f"/series/{SERIES}/markets/{m['ticker']}/candlesticks", f"/historical/markets/{m['ticker']}/candlesticks"):
        d = get(path, start_ts=start, end_ts=close, period_interval=1)
        if d and d.get("candlesticks"):
            return d["candlesticks"]
    return []

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--days", type=int, default=14)
    days = ap.parse_args().days
    ms = list_markets(days)
    print(f"Fetching 1-minute candles for {len(ms)} markets (about {len(ms)*0.15/60:.0f}+ minutes)...")
    rows = []
    for i, m in enumerate(ms):
        ws = pd.Timestamp(m["close_time"]) - pd.Timedelta(minutes=15)
        for c in candles(m):
            minute = round((c["end_period_ts"] - ws.timestamp()) / 60)
            ya = val(c.get("yes_ask") or c.get("ask"), "close"); yb = val(c.get("yes_bid") or c.get("bid"), "close")
            if 3 <= minute <= 12 and ya and yb:
                rows.append(dict(window_start=ws.isoformat(), minute=minute, yes_ask=ya, no_ask=round(1 - yb, 4),
                                 result=int(m["result"] == "yes")))
        if i % 50 == 0: print(f"  {i}/{len(ms)}")
        time.sleep(0.15)
    df = pd.DataFrame(rows)
    df.to_csv("kalshi_history.csv", index=False)
    print(f"Saved {len(df)} rows ({df.window_start.nunique() if len(df) else 0} windows) to kalshi_history.csv")
    if df.empty: print("No rows: send Claude the messages above so the field names can be fixed.")
