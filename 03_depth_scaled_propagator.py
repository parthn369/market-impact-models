"""
Market Impact project, part 3: plain propagator vs. depth-scaled propagator.

Each trade's push = (how big the push is when the trade hits) x (how much of it is left now)
  plain:        push size ~ sign * sqrt(trade size)            (ignores the book)
  depth-scaled: push size ~ sign * trade size / depth at the time (thin books move more)

The simulated market alternates between thick and thin books. Both models are fit on the
first half and tested on the second half, overall and in thin-book periods only.

Run: python 03_depth_scaled_propagator.py
"""

import numpy as np

rng = np.random.default_rng(21)
N, L, H = 80_000, 40, 10                       # trades, kernel length, horizon (trades)


def long_memory_signs(n, active=4, tail=1.5):
    """Big parent orders split into many same-direction child trades."""
    sides = rng.choice([1, -1], active)
    left = (rng.pareto(tail, active) * 5 + 1).astype(int)
    out = np.empty(n)
    for t in range(n):
        k = rng.integers(active)
        out[t] = sides[k]
        left[k] -= 1
        if left[k] <= 0:
            sides[k], left[k] = rng.choice([1, -1]), int(rng.pareto(tail) * 5) + 1
    return out


signs = long_memory_signs(N)
size = rng.lognormal(4, 0.8, N)                                     # trade sizes
regime = np.repeat(rng.choice([300.0, 1500.0], N // 2000 + 1), 2000)[:N]   # thin vs thick periods
depth = regime * rng.lognormal(0, 0.3, N)                           # book depth at each trade

G = 1.0 / (1 + np.arange(L)) ** 0.4                                 # how a push fades
f = np.diff(np.concatenate([[0], G]))                               # step-by-step response

push_true = signs * size / depth * 8                                # true push depends on depth
dp = np.convolve(push_true, f)[:N] + rng.normal(0, 2.0, N)          # price change per trade (noisy, like real data)


def lagged(x):
    return np.column_stack([np.roll(x, k) for k in range(L)])[L:]


def r2(a, p):
    return 1 - ((a - p) ** 2).sum() / ((a - a.mean()) ** 2).sum()


def evaluate(x_input, name):
    X, y = lagged(x_input), dp[L:]
    split = len(y) // 2
    coef, *_ = np.linalg.lstsq(X[:split], y[:split], rcond=None)    # fit on first half
    pred = X @ coef
    idx = range(split, len(y) - H, H)                               # 10-trade windows, test half
    act = np.array([y[i:i + H].sum() for i in idx])
    pr = np.array([pred[i:i + H].sum() for i in idx])
    thin = np.array([regime[L + i] < 1000 for i in idx])
    print(f"  {name:13s} R^2 overall {r2(act, pr):.2f} | thin-book periods {r2(act[thin], pr[thin]):.2f}"
          f" | thick-book periods {r2(act[~thin], pr[~thin]):.2f}")


print("Out-of-sample R^2 for 10-trade price moves:")
evaluate(signs * np.sqrt(size), "Plain")
evaluate(signs * size / depth, "Depth-scaled")
print("\nThe plain model uses one average push size for every condition: too small in thin books,")
print("too big in thick books. Scaling each push by depth at the time fixes both.")
