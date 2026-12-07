# Factor Portfolio with Options Hedge Overlay

A long-only, factor-tilted S&P 500 equity portfolio (value, momentum, quality,
low-vol) with a simulated options-hedge overlay, backtested day-by-day over
2015–2024 with realized transaction costs. The project compares the unhedged
factor book against three hedge variants — always-on rolled puts,
momentum-conditional puts, and a long strangle — to answer one question: after
premium drag and trading costs, does hedging actually improve risk-adjusted
returns, or does the cost dominate?

## Headline result

**Every hedge variant reduced risk-adjusted returns over 2015–2024.** Premium
drag dominated across a predominantly bullish decade with only two stress events.

| Variant | Ann. return | Sharpe | Max drawdown | Premium/yr |
|---|---|---|---|---|
| **No hedge** | 10.1% | **0.56** | −38.2% | — |
| Always-on puts | 8.2% | 0.46 | −38.2% | 3.82% |
| Momentum-conditional puts | 8.4% | 0.46 | −38.2% | 1.62% |
| Long strangle | 7.2% | **0.39** | −38.2% | 8.45% |
| SPY buy-and-hold | 13.1% | 0.69 | −33.7% | — |

Hedge-adjusted alpha was negative for all three overlays, and the maximum
drawdown was unchanged at −38.2% even for the hedged variants — the puts settle
only at quarter-end, so they never reduced the COVID intra-quarter trough.

📊 **[Full research note →](results/performance_writeup.md)** ·
![Equity curves](results/equity_curve_all_variants.png)

## Repository structure

```
src/
    data.py        # fetch & cache constituents, prices, fundamentals, VIX, rates
    factors.py     # value, momentum, quality, low-vol factors; composite scoring
    portfolio.py   # top-quintile construction and realized-turnover measurement
    options.py     # Black-Scholes (from scratch) + Greeks + skew + hedge engine
    backtest.py    # day-by-day P&L, four hedge variants, performance metrics
    report.py      # kurtosis, low-vol overlap, hedge-adjusted alpha, crisis
                   #   attribution, and the final charts (cached backtest layer)
scripts/
    validate.py            # Week 1 data-layer proof of concept
    validate_session2.py   # factors + unhedged backtest
    validate_session3.py   # Black-Scholes, hedge engine, four hedged backtests
    validate_session4.py   # kurtosis, overlap, alpha, crisis attribution, charts
data/             # cached parquet (gitignored); SimFin bulk data in data/simfin/
                  #   bt_cache/ holds pickled backtest results for fast re-analysis
results/          # generated charts, tables, and the performance writeup
```

## Setup

Requires Python 3.11+.

```bash
pip install -r requirements.txt
```

Equity prices, VIX (^VIX) and the risk-free rate (^IRX) come from yfinance with
no key required. Fundamentals use SimFin; set a free API key to enable full
historical fundamentals:

```bash
export SIMFIN_API_KEY=your_key   # get one free at https://app.simfin.com/login
```

Without a key the code falls back to yfinance fundamentals where available and
scores the rest on price-based factors. The S&P 500 constituent history is
reconstructed from Wikipedia's change table. The first run downloads and caches
everything to `data/` as parquet (the SimFin bulk download takes a few minutes);
subsequent runs load from cache.

## Reproducing the results

```bash
python scripts/validate.py            # 1. data layer
python scripts/validate_session2.py   # 2. factors + unhedged backtest
python scripts/validate_session3.py   # 3. options pricing + four hedged backtests
python scripts/validate_session4.py   # 4. analysis, charts, writeup checks
```

`validate_session4.py` pulls backtest results from a pickle cache in
`data/bt_cache/` (warmed on first run); pass `--force` to rebuild every variant
from scratch. It runs the kurtosis analysis, the low-vol overlap comparison, the
hedge-adjusted alpha regressions, and the crisis attribution, regenerates the
four charts in `results/`, and confirms the writeup is present.

## Methodology notes

- **Universe / survivorship bias** — point-in-time S&P 500 membership is rebuilt
  from Wikipedia's change history. Roughly 46 delisted tickers cannot be priced
  and are dropped; residual bias is on the order of 1–2% per year of inflated
  returns, acknowledged in the writeup.
- **Look-ahead bias** — SimFin fundamentals are filtered on *publish date*, not
  fiscal period end.
- **Factors** — value (TTM earnings yield), momentum (12-1), quality (ROE / low
  leverage / low accruals), low-vol (inverse 252-day realized vol), combined with
  equal AQR-style weights into a top-quintile equal-weight book, rebalanced
  quarterly.
- **Costs** — 10 bps per side on measured one-way turnover.
- **Options** — Black-Scholes priced from scratch off VIX × 1.10 (a fixed skew
  multiplier for OTM puts), 5% OTM strikes, 3-month tenor, 50% notional coverage,
  European expiry-only settlement.

## Limitations

The simulated Black-Scholes pricing — even with the 1.10 skew multiplier — likely
understates the real cost of OTM puts, which biases results modestly *in favor* of
the hedge; the hedge still lost. European expiry-only settlement means a put never
reduced the intra-quarter maximum drawdown, and prevents intra-quarter
monetization a real hedger could capture. The factor book carries residual
survivorship bias, and SimFin's fundamentals coverage has gaps (notably for
financials). The 2015–2024 sample contains only two stress events (2020, 2022); a
sample including 2008 would likely treat the hedge more favorably. Conclusions are
specific to this period and construction. See the
[writeup](results/performance_writeup.md) for the full discussion and what a more
promising design (long/short construction, selling rather than buying volatility)
would look like.
```
