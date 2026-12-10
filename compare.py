"""Compare four ideas on the SAME windows and the SAME fixed stake size:
   A) edge-filtered, hold to settlement      (current bot)
   B) bet EVERY market, hold to settlement
   C) edge-filtered + early exit
   D) bet EVERY market + early exit
Early exit rule: sell when the bid (minus the exit fee) beats the model's value of holding."""
import numpy as np, pandas as pd
from kalshi_btc15_bot import model_prob, kalshi_fee, metrics

def prob(r, P):
    sg = r.sigma ** (1 - P["fast"]) * r.sigf ** P["fast"] if P["fast"] else r.sigma
    if not sg > 0:
        return None
    p = model_prob(r.S, r.K, sg, r.tau, r.z, P["k_mr"], r.ofi, P["k_of"], P["tail"])
    mid = (r.yes_ask + 1 - r.no_ask) / 2
    return mid + P["lam"] * (p - mid)

def run_variant(rows, entry, P, bet_all, exit_on, exit_margin=0.0, stake=0.02, bankroll=1000.0, max_contracts=200):
    bk, out = bankroll, []
    for ts, r in rows[entry].items():
        p = prob(r, P)
        if p is None or bk <= 1:
            continue
        if not bet_all and (np.isnan(r.bw) or r.bw > P["bw_cap"]):
            continue
        fee = lambda q: 0.07 * q * (1 - q)
        ey, en = p - r.yes_ask - fee(r.yes_ask), (1 - p) - r.no_ask - fee(r.no_ask)
        side, edge, ask = ("YES", ey, r.yes_ask) if ey >= en else ("NO", en, r.no_ask)
        if not bet_all and edge < P["min_edge"]:
            continue
        n = int(min(bk * stake / ask, max_contracts))
        if n < 1:
            continue
        pnl = None
        if exit_on:
            for m in range(entry + 1, 13):
                r2 = rows[m].get(ts)
                p2 = prob(r2, P) if r2 is not None else None
                if p2 is None:
                    continue
                bid = 1 - (r2.no_ask if side == "YES" else r2.yes_ask)
                hold_value = p2 if side == "YES" else 1 - p2
                if bid - fee(bid) > hold_value + exit_margin:
                    pnl = n * (bid - ask) - kalshi_fee(n, ask) - kalshi_fee(n, bid)
                    break
        if pnl is None:
            won = r.win_yes if side == "YES" else (not r.win_yes)
            pnl = (n * (1 - ask) if won else -n * ask) - kalshi_fee(n, ask)
        bk += pnl
        out.append(dict(ts=ts, side=side, ask=ask, n=n, edge=edge, pnl=pnl, won=pnl > 0, bankroll=bk))
    return pd.DataFrame(out)

def compare_all(rows, entry, P, exit_margin=0.0, stake=0.02, bankroll=1000.0):
    names = {("A", False, False): "A. Edge-filtered, hold",
             ("B", True, False): "B. Bet every market, hold",
             ("C", False, True): "C. Edge-filtered + early exit",
             ("D", True, True): "D. Every market + early exit"}
    res, tables = {}, []
    for (k, bet_all, ex), name in names.items():
        t = run_variant(rows, entry, P, bet_all, ex, exit_margin, stake, bankroll)
        res[name] = t
        if t.empty:
            tables.append(dict(strategy=name, trades=0)); continue
        cut = t["ts"].quantile(0.7)
        m_all, m_new = metrics(t, bankroll), metrics(t[t["ts"] > cut], bankroll)
        tables.append(dict(strategy=name, trades=m_all["trades"], win_rate=m_all["win_rate"], total_pnl=m_all["total_pnl"],
                           t_stat=m_all["t_stat"], max_dd_pct=m_all["max_dd_pct"],
                           last30_pnl=m_new.get("total_pnl"), last30_t=m_new.get("t_stat")))
    return pd.DataFrame(tables), res

def make_rows(wm):
    """wm: {minute: windows DataFrame} -> {minute: {ts: row}}"""
    return {m: {r.ts: r for r in w.itertuples()} for m, w in wm.items()}
