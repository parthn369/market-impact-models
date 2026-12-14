# Market Impact Models: Order-Flow Imbalance, Hawkes Processes and Propagators

How do trades move prices, how long does that push last, and why does the same order cost more in a thin book? This repo builds the three standard microstructure tools for those questions and checks each one on simulated markets where the true answer is known, so the estimators are proven before they touch licensed market data.

| Script | Model | Question it answers |
|---|---|---|
| `01_order_flow_imbalance.py` | Level-1 limit order book + **OFI** (Cont, Kukanov & Stoikov 2014) | Does net pressure at the best quotes explain short-term price moves, and how does book depth change that? |
| `02_hawkes_propagator.py` | **Hawkes process** (MLE via Ogata thinning + recursive likelihood) and **propagator model** (Bouchaud et al.) | How clustered is trading? How fast does a trade's impact decay? |
| `03_depth_scaled_propagator.py` | **Depth-scaled propagator** | Does scaling each trade's impact by the current depth explain prices better across thin and thick books? |

## Results

All numbers come from running the scripts (fixed seeds, so they are reproducible). Every "out-of-sample" figure is fit on the first half of the data and tested on the second half.

**Order-flow imbalance** (1,000 buckets from a 200,000-event simulated book)
- Price change = β × OFI explains **R² = 0.36** of bucket mid-price moves.
- The same OFI moves a **thin book 7× more** than a thick one (β = 0.0022 vs 0.0003 ticks per unit).

**Hawkes process** (6,216 simulated trades)
- MLE recovers μ = 0.52, α = 0.80, β = 1.20 (true values 0.50 / 0.80 / 1.20).
- Branching ratio **0.66**: two-thirds of trades are triggered by earlier trades rather than outside news.

**Propagator model** (60,000 trades with long-memory signs from split parent orders)
- Trade-sign autocorrelation stays positive out to lag 50 (0.21 / 0.18 / 0.12 at lags 1 / 10 / 50).
- The estimated impact kernel matches the true power-law decay: G(0, 5, 20, 49) = 1.00, 0.49, 0.29, 0.21.
- 10-trade price moves: **R² 0.66 vs 0.41** for a square-root, no-decay baseline.

**Depth-scaled vs plain propagator** (80,000 trades, alternating thin/thick books, noisy prices)

| Model | Overall R² | Thin-book R² | Thick-book R² |
|---|---|---|---|
| Plain (sign × √size) | 0.21 | 0.36 | −0.07 |
| Depth-scaled (sign × size / depth) | **0.37** | **0.53** | 0.05 |

A single average push size is too small in thin books and too large in thick ones. Conditioning on depth fixes most of that. Thick-book periods stay hard to explain because there the noise dominates the small impact.

## Script output (simulated data)

Exact output of the three scripts (fixed seeds, so you get the same numbers):

```text
$ python 01_order_flow_imbalance.py
Buckets: 1000
Price change (ticks) = 0.00082 x OFI     R^2 = 0.36
-> net buying pressure at the best quotes predicts the short-term price move.

Impact of OFI by book depth (beta = ticks moved per unit of OFI):
  thin   book: beta = 0.00218
  medium book: beta = 0.00103
  thick  book: beta = 0.00031
-> the same order flow moves a thin book much more (think RTY vs ES futures).

$ python 02_hawkes_propagator.py
PART A - Hawkes process
  Trades simulated: 6,216 over 4000 seconds
  True      mu=0.50 alpha=0.80 beta=1.20 branching=0.67
  Estimated mu=0.52 alpha=0.80 beta=1.20 branching=0.66
  -> about 66% of trades were triggered by earlier trades, not by outside news.
  Clustering check: std/mean of gaps between trades = 1.69 (1.0 would mean random, no clustering)

PART B - Propagator model
  Autocorrelation of trade signs at lag 1 / 10 / 50: 0.21 / 0.18 / 0.12
  -> trade signs are predictable for a long time, yet prices stay hard to predict,
     so each trade's impact must fade. That is what the propagator captures.
  Estimated kernel G at lag 0 / 5 / 20 / 49: 1.00 / 0.49 / 0.29 / 0.21  (true 1.00 / 0.49 / 0.30 / 0.21)
  Out-of-sample R^2 for 10-trade price moves: propagator 0.66 vs square-root baseline 0.41

$ python 03_depth_scaled_propagator.py
Out-of-sample R^2 for 10-trade price moves:
  Plain         R^2 overall 0.21 | thin-book periods 0.36 | thick-book periods -0.07
  Depth-scaled  R^2 overall 0.37 | thin-book periods 0.53 | thick-book periods 0.05

The plain model uses one average push size for every condition: too small in thin books,
too big in thick books. Scaling each push by depth at the time fixes both.
```

## How this is used in practice

- **Execution algos and TCA.** Broker and bank execution desks forecast impact before they slice a parent order (VWAP, POV, implementation-shortfall algos). The propagator says *how fast* to trade: impact decays, so spacing child orders lets the price recover. The depth term says *when*: trade more when the book is thick.
- **Market making.** OFI is one of the strongest short-horizon signals at the top of the book. Market makers use it to skew quotes and avoid adverse selection when one-sided flow builds.
- **Risk and surveillance.** A rising Hawkes branching ratio means the market is feeding on itself (flash-crash dynamics). Exchanges and risk teams watch it as an early warning sign of endogenous instability.
- **Portfolio managers** use impact models to estimate capacity: how large a strategy can get before its own trading eats the alpha.

## Data

Real order-book data (LOBSTER for Nasdaq equities, exchange feeds for futures) is licensed and can't be redistributed, so this public repo ships with **simulated** limit order books instead. They are built with known ground truth, which also proves each estimator recovers the true parameters. The models take the same inputs a real feed provides (best bid/ask prices and sizes, trade signs and sizes, timestamps), so with licensed data access they run on real markets unchanged.

I have also run this work on licensed real order-book data. That data and its outputs are kept out of this repo under the licence terms, and I can walk through them with anyone who has appropriate data access.

Next steps on real data: multivariate Hawkes models (buys and sells exciting each other) with power-law kernels, and impact kernels conditioned on depth and volatility regime, tested for out-of-sample stability.

## Run it

```bash
pip install -r requirements.txt
python 01_order_flow_imbalance.py
python 02_hawkes_propagator.py
python 03_depth_scaled_propagator.py
```
Each script runs in a few seconds.

## References
- Cont, Kukanov & Stoikov (2014), *The Price Impact of Order Book Events*
- Bouchaud, Gefen, Potters & Wyart (2004), *Fluctuations and response in financial markets*
- Hawkes (1971); Ogata (1981) thinning algorithm
- Bouchaud, Bonart, Donier & Gould (2018), *Trades, Quotes and Prices*
