"""Position sizing and risk controls.
Sizing = fractional Kelly on the FEE-ADJUSTED price, using a lower confidence bound on the win probability
(model estimates are noisy, so we bet on a pessimistic q, not the point estimate)."""
import math

def fee_pc(c):
    return 0.07 * c * (1 - c)

def size_contracts(bk, q, ask, kelly=0.25, max_frac=0.05, max_contracts=200, n_eff=300, z=1.0, scale=1.0, min_one=True, tiny=False):
    """Returns (contracts, stake_fraction). q = model win prob for the side being bought, ask = its price."""
    c = ask + fee_pc(ask)                                   # all-in cost per $1-payout contract
    q_lcb = q - z * math.sqrt(max(q * (1 - q), 1e-9) / n_eff)   # pessimistic win probability
    f = max(0.0, (q_lcb - c) / (1 - c))                     # full Kelly stake fraction for a binary contract
    f = min(kelly * f * scale, max_frac)                    # fractional Kelly, capped per trade
    n = int(min(bk * f / c, max_contracts))
    if n < 1 and min_one and f > 0 and c <= 0.6 * bk and (tiny or bk * f >= 0.5 * c):
        n = 1          # tiny-account mode: buy ONE contract whenever Kelly is positive (knowingly above Kelly size)
    return n, f

class Breaker:
    """Daily loss stop + drawdown scaling/halt. Call update(ts, bankroll) before each trade."""
    def __init__(self, bk, daily_stop=0.10, dd_halve=0.20, dd_halt=0.40):
        self.peak, self.day, self.day_start = bk, None, bk
        self.daily_stop, self.dd_halve, self.dd_halt, self.halted = daily_stop, dd_halve, dd_halt, False

    def update(self, ts, bk):
        """Returns size multiplier: 0 = no trading, 0.5 = reduced, 1 = normal."""
        d = ts.date()
        if d != self.day:
            self.day, self.day_start = d, bk
        self.peak = max(self.peak, bk)
        dd = 1 - bk / self.peak
        if dd >= self.dd_halt:
            self.halted = True
            return 0.0
        if bk < self.day_start * (1 - self.daily_stop):
            return 0.0
        return 0.5 if dd >= self.dd_halve else 1.0
