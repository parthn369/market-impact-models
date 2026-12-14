"""
Market Impact project, part 1: the limit order book and order-flow imbalance (OFI).

1. Simulate a simple limit order book (best bid / best ask queues) event by event,
   the way LOBSTER data records it: limit orders added, cancelled, and market orders executed.
2. Compute order-flow imbalance (OFI) over short time buckets.
3. Show that OFI explains short-term price moves, and that the same OFI moves the price
   more when the book is thin (less depth).

Run: python 01_order_flow_imbalance.py
"""

import numpy as np
import pandas as pd

rng = np.random.default_rng(11)
TICK = 0.01


def simulate_book(n_events=200_000):
    """Level-1 book: one bid price/queue and one ask price/queue, spread fixed at one tick."""
    bid, ask = 100.00, 100.01
    bq, aq = 500, 500                     # contracts/shares waiting at best bid and best ask
    depth_level = 500                     # typical queue size; changes over the day (thick vs thin)
    rows = []
    for i in range(n_events):
        if i % 20_000 == 0:               # switch between thick and thin periods
            depth_level = rng.choice([150, 500, 1200])
        r = rng.random()
        size = int(rng.exponential(60)) + 1
        if r < 0.22:   bq += size                       # limit buy added at best bid
        elif r < 0.44: aq += size                       # limit sell added at best ask
        elif r < 0.57: bq = max(bq - size, 0)           # cancellation at bid
        elif r < 0.70: aq = max(aq - size, 0)           # cancellation at ask
        elif r < 0.85: aq -= size                       # market BUY eats the ask queue
        else:          bq -= size                       # market SELL eats the bid queue

        if aq <= 0:      # ask queue wiped out -> price ticks up
            bid, ask = bid + TICK, ask + TICK
            bq, aq = int(rng.exponential(depth_level)) + 1, int(rng.exponential(depth_level)) + 1
        elif bq <= 0:    # bid queue wiped out -> price ticks down
            bid, ask = bid - TICK, ask - TICK
            bq, aq = int(rng.exponential(depth_level)) + 1, int(rng.exponential(depth_level)) + 1
        rows.append((i, round(bid, 2), bq, round(ask, 2), aq))
    return pd.DataFrame(rows, columns=["event", "bid", "bid_size", "ask", "ask_size"])


def order_flow_imbalance(book):
    """
    OFI per event (Cont, Kukanov & Stoikov): net pressure at the best quotes.
      Bid side: bid queue grows or bid price rises  -> buying pressure (+)
      Ask side: ask queue grows or ask price falls  -> selling pressure (-)
    """
    b, bs, a, as_ = book["bid"], book["bid_size"], book["ask"], book["ask_size"]
    pb, pbs, pa, pas = b.shift(), bs.shift(), a.shift(), as_.shift()
    e = ((b >= pb) * bs - (b <= pb) * pbs) - ((a <= pa) * as_ - (a >= pa) * pas)
    return e.fillna(0)


def main():
    book = simulate_book()
    book["mid"] = (book["bid"] + book["ask"]) / 2
    book["ofi"] = order_flow_imbalance(book)
    book["depth"] = (book["bid_size"] + book["ask_size"]) / 2

    # Aggregate into buckets of 200 events (stand-in for e.g. 10-second intervals)
    book["bucket"] = book["event"] // 200
    g = book.groupby("bucket").agg(ofi=("ofi", "sum"), mid_start=("mid", "first"),
                                   mid_end=("mid", "last"), depth=("depth", "mean"))
    g["dmid_ticks"] = (g["mid_end"] - g["mid_start"]) / TICK

    # Regression: price change = beta * OFI
    beta = (g["ofi"] * g["dmid_ticks"]).sum() / (g["ofi"] ** 2).sum()
    resid = g["dmid_ticks"] - beta * g["ofi"]
    r2 = 1 - (resid ** 2).sum() / ((g["dmid_ticks"] - g["dmid_ticks"].mean()) ** 2).sum()
    print(f"Buckets: {len(g)}")
    print(f"Price change (ticks) = {beta:.5f} x OFI     R^2 = {r2:.2f}")
    print("-> net buying pressure at the best quotes predicts the short-term price move.\n")

    # Same OFI, different depth: thin books move more
    g["depth_bucket"] = pd.qcut(g["depth"], 3, labels=["thin", "medium", "thick"])
    print("Impact of OFI by book depth (beta = ticks moved per unit of OFI):")
    for name, sub in g.groupby("depth_bucket", observed=True):
        b_ = (sub["ofi"] * sub["dmid_ticks"]).sum() / (sub["ofi"] ** 2).sum()
        print(f"  {name:6s} book: beta = {b_:.5f}")
    print("-> the same order flow moves a thin book much more (think RTY vs ES futures).")


if __name__ == "__main__":
    main()
