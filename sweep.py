"""Exhaustive (but practical) parameter sweep. Probabilities are computed once per model setting and the
min_edge / bandwidth filters are applied as cheap masks, so thousands of combinations run in seconds."""
import itertools, math
import numpy as np, pandas as pd

_erf = np.frompyfunc(math.erf, 1, 1)

def grid(use_flow):
    return dict(k_mr=[0.0, 0.02, 0.05], k_of=[0.0, 0.2, 0.4] if use_flow else [0.0], tail=[0.0, 1.0],
                lam=[0.3, 0.5, 0.7, 1.0], fast=[0.0, 0.5], min_edge=[0.02, 0.04, 0.06, 0.08], bw_cap=[0.9, 1.0])

def count(entries, g):
    n = len(entries)
    for v in g.values():
        n *= len(v)
    return n

def prob_vec(w, k_mr, k_of, tail, lam, fast):
    S, K, tau = w.S.values, w.K.values, w.tau.values.astype(float)
    sg = w.sigma.values ** (1 - fast) * w.sigf.values ** fast if fast else w.sigma.values
    z, ofi = np.nan_to_num(w.z.values), np.nan_to_num(w.ofi.values)
    with np.errstate(all="ignore"):
        x = (np.log(S / K) - k_mr * z * sg * tau) / (sg * np.sqrt(tau)) + k_of * ofi
        pn = 0.5 * (1 + _erf(x / math.sqrt(2)).astype(float))
        pl = 1 / (1 + np.exp(-x * math.pi / math.sqrt(3)))
    p = (1 - tail) * pn + tail * pl
    mid = (w.yes_ask.values + 1 - w.no_ask.values) / 2
    p = mid + lam * (p - mid)
    p[~(sg > 0)] = np.nan
    return p

def _stats(r):
    n = len(r)
    if n < 2:
        return n, 0.0, 0.0
    return n, r.mean(), r.mean() / (r.std() / math.sqrt(n) + 1e-9)

def sweep(data, entries, g, progress=None):
    keys = ["k_mr", "k_of", "tail", "lam", "fast"]
    sets = [(e, *c) for e in entries for c in itertools.product(*[g[k] for k in keys])]
    rows, total = [], count(entries, g)
    for i, (e, k_mr, k_of, tail, lam, fast) in enumerate(sets):
        w = data[e]; n = len(w)
        if n < 100:
            continue
        a, b = int(n * .6), int(n * .8)
        p = prob_vec(w, k_mr, k_of, tail, lam, fast)
        ya, na = w.yes_ask.values, w.no_ask.values
        ey, en = p - ya - .07 * ya * (1 - ya), (1 - p) - na - .07 * na * (1 - na)
        yes = ey >= en
        edge, ask = np.where(yes, ey, en), np.where(yes, ya, na)
        won = np.where(yes, w.win_yes.values, ~w.win_yes.values)
        ret = (np.where(won, 1 - ask, -ask) - .07 * ask * (1 - ask)) / ask          # return on capital risked
        okb = np.isfinite(p) & ~np.isnan(w.bw.values)
        for me in g["min_edge"]:
            for bc in g["bw_cap"]:
                m = okb & (edge >= me) & (w.bw.values <= bc)
                ntr, _, ttr = _stats(ret[:a][m[:a]])
                nva, mva, tva = _stats(ret[a:b][m[a:b]])
                good = ntr >= 30 and nva >= 30
                rows.append(dict(entry=e, k_mr=k_mr, k_of=k_of, tail=tail, lam=lam, fast=fast, min_edge=me, bw_cap=bc,
                                 train_t=ttr if good else -9, val_t=tva if good else -9, val_trades=nva,
                                 val_ret_pct=100 * mva))
        if progress and (i % 10 == 0 or i == len(sets) - 1):
            progress((i + 1) / len(sets), (i + 1) * len(g["min_edge"]) * len(g["bw_cap"]), total)
    lb = pd.DataFrame(rows)
    lb["robust"] = lb[["train_t", "val_t"]].min(axis=1)
    return lb.sort_values("robust", ascending=False).reset_index(drop=True)
