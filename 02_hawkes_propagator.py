"""
Market Impact project, part 2: Hawkes processes and propagator models.

Part A - Hawkes process: trades arrive in clusters (each trade makes more trades likely).
   1. Simulate trade arrival times from a Hawkes process.
   2. Estimate its parameters by maximum likelihood.
   3. Read the branching ratio = share of trades triggered by earlier trades.

Part B - Propagator model: each trade pushes the price, and that push fades over time.
   1. Simulate trade signs with long memory (big orders split into many child trades)
      and prices driven by a decaying impact kernel G.
   2. Estimate the kernel G from data by regression.
   3. Explain 10-trade price moves out-of-sample: propagator vs. a square-root baseline.

Run: python 02_hawkes_propagator.py
"""

import numpy as np
from scipy.optimize import minimize

rng = np.random.default_rng(5)


# =====================  PART A: HAWKES PROCESS  =====================
# Intensity (expected trades per second at time t):
#   lambda(t) = mu + sum over past trades t_i of  alpha * exp(-beta * (t - t_i))
#   mu    = baseline rate (trades that happen "on their own")
#   alpha = jump in intensity right after each trade
#   beta  = how fast that extra intensity decays
#   alpha / beta = branching ratio (average number of trades each trade triggers)

def simulate_hawkes(mu, alpha, beta, T):
    """Ogata thinning: propose candidate times, accept each with prob lambda(t)/upper bound."""
    times, t, excite = [], 0.0, 0.0
    while True:
        lam_bar = mu + excite                      # intensity can only fall until the next event
        w = rng.exponential(1 / lam_bar)
        t += w
        if t > T:
            break
        excite *= np.exp(-beta * w)                # decay since the last check
        if rng.random() <= (mu + excite) / lam_bar:
            times.append(t)
            excite += alpha                        # each accepted trade boosts intensity
    return np.array(times)


def hawkes_neg_loglik(params, times, T):
    mu, alpha, beta = np.exp(params)               # optimise in logs so all stay positive
    A, ll, prev = 0.0, 0.0, 0.0
    for t in times:
        A = np.exp(-beta * (t - prev)) * A         # recursive sum of past excitations
        ll += np.log(mu + alpha * A)
        A += 1.0
        prev = t
    compensator = mu * T + (alpha / beta) * np.sum(1 - np.exp(-beta * (T - times)))
    return -(ll - compensator)


def part_a():
    true = dict(mu=0.5, alpha=0.8, beta=1.2)
    T = 4000.0
    times = simulate_hawkes(**true, T=T)
    res = minimize(hawkes_neg_loglik, x0=np.log([1.0, 0.5, 2.0]), args=(times, T), method="L-BFGS-B")
    mu, alpha, beta = np.exp(res.x)
    print("PART A - Hawkes process")
    print(f"  Trades simulated: {len(times):,} over {T:.0f} seconds")
    print(f"  True      mu={true['mu']:.2f} alpha={true['alpha']:.2f} beta={true['beta']:.2f} "
          f"branching={true['alpha'] / true['beta']:.2f}")
    print(f"  Estimated mu={mu:.2f} alpha={alpha:.2f} beta={beta:.2f} branching={alpha / beta:.2f}")
    print(f"  -> about {alpha / beta:.0%} of trades were triggered by earlier trades, not by outside news.")
    gaps = np.diff(times)
    print(f"  Clustering check: std/mean of gaps between trades = {gaps.std() / gaps.mean():.2f} "
          f"(1.0 would mean random, no clustering)\n")


# =====================  PART B: PROPAGATOR MODEL  =====================
# Price = sum over past trades of  G(time since trade) * sign of trade  + noise
#   sign = +1 buyer-initiated, -1 seller-initiated
#   G(l) = impact still left l trades after the trade; it decays (transient impact)

def simulate_signs(n, active=4, tail=1.5):
    """Long-memory signs: several big 'parent' orders are worked at once, each split into
    many child trades. Parent sizes are heavy-tailed, so signs stay correlated for a long time."""
    sides = rng.choice([1, -1], active)
    left = (rng.pareto(tail, active) * 5 + 1).astype(int)
    signs = np.empty(n, dtype=int)
    for t in range(n):
        k = rng.integers(active)
        signs[t] = sides[k]
        left[k] -= 1
        if left[k] <= 0:
            sides[k] = rng.choice([1, -1])
            left[k] = int(rng.pareto(tail) * 5) + 1
    return signs


def part_b():
    n, L = 60_000, 50
    signs = simulate_signs(n)
    vols = rng.lognormal(4, 1, n)                                  # trade sizes
    x = signs * np.sqrt(vols) / np.sqrt(vols).mean()               # signed size: sign * sqrt(volume)
    lags = np.arange(L)
    G_true = 1.0 / (1 + lags) ** 0.4                               # power-law decay (in ticks)
    f_true = np.diff(np.concatenate([[0], G_true]))                # one-step price response
    dp = np.convolve(x, f_true)[:n] + rng.normal(0, 0.6, n)        # price change per trade
    
    # Sign autocorrelation: buys follow buys for a long time (order splitting)
    def acf(x, k): return np.corrcoef(x[:-k], x[k:])[0, 1]
    print("PART B - Propagator model")
    print("  Autocorrelation of trade signs at lag 1 / 10 / 50: "
          f"{acf(signs, 1):.2f} / {acf(signs, 10):.2f} / {acf(signs, 50):.2f}")
    print("  -> trade signs are predictable for a long time, yet prices stay hard to predict,")
    print("     so each trade's impact must fade. That is what the propagator captures.")

    # Estimate the kernel: regress each price change on the current and past L-1 signed sizes
    X = np.column_stack([np.roll(x, k) for k in range(L)])[L:]
    y = dp[L:]
    split = len(y) // 2                                            # first half train, second half test
    f_hat, *_ = np.linalg.lstsq(X[:split], y[:split], rcond=None)
    G_hat = np.cumsum(f_hat)
    print(f"  Estimated kernel G at lag 0 / 5 / 20 / 49: "
          f"{G_hat[0]:.2f} / {G_hat[5]:.2f} / {G_hat[20]:.2f} / {G_hat[49]:.2f}  (true "
          f"{G_true[0]:.2f} / {G_true[5]:.2f} / {G_true[20]:.2f} / {G_true[49]:.2f})")

    # Explain 10-trade price moves on the TEST half
    H = 10
    pred_dp = X @ f_hat
    actual_H = np.array([y[i:i + H].sum() for i in range(split, len(y) - H, H)])
    prop_H = np.array([pred_dp[i:i + H].sum() for i in range(split, len(y) - H, H)])
    # Square-root baseline: the 10-trade move is c * (sum of sign * sqrt(size)) over those trades,
    # i.e. every trade has the same permanent impact - no decay, no memory of earlier trades.
    sq = x[L:]
    tr_sum = np.array([sq[i:i + H].sum() for i in range(0, split - H, H)])
    tr_act = np.array([y[i:i + H].sum() for i in range(0, split - H, H)])
    c = (tr_sum @ tr_act) / (tr_sum @ tr_sum)
    base_H = np.array([c * sq[i:i + H].sum() for i in range(split, len(y) - H, H)])

    def r2(a, p): return 1 - ((a - p) ** 2).sum() / ((a - a.mean()) ** 2).sum()
    print(f"  Out-of-sample R^2 for 10-trade price moves: propagator {r2(actual_H, prop_H):.2f} "
          f"vs square-root baseline {r2(actual_H, base_H):.2f}")


if __name__ == "__main__":
    part_a()
    part_b()
