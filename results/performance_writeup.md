# Does an Options Hedge Improve a Factor Portfolio? A 2015–2024 Backtest

*A research note on a long-only S&P 500 factor portfolio with four simulated
options-hedge overlays.*

![Equity curves: hedge variants vs SPY](equity_curve_all_variants.png)

## Executive summary

Over 2015–2024, layering a systematic options hedge on a long-only,
factor-tilted S&P 500 portfolio **reduced risk-adjusted returns under every
construction we tested.** The unhedged factor book earned a 0.56 Sharpe ratio
(10.1% annualized return, 16.4% volatility). Rolling quarterly 5%-out-of-the-money
puts cut that to 0.46; conditioning those puts on negative trailing momentum left
it at 0.46; and a long 5%-OTM strangle — the most ambitious variant, designed to
monetize fat tails on both sides — dragged it down to 0.39, the worst of the
field. Sortino ratios move in lockstep, so the hedges did not even buy a better
*downside*-adjusted return for their cost. The mechanism is not subtle: premium
drag ran from 1.6% of NAV per year (the momentum-conditional puts) to 8.5% per
year (the strangle), and across the full decade the cumulative premium paid
exceeded the cumulative option payoff for all three hedged variants. The hedge
bought something real in exactly one window — the first quarter of 2020 — and
even there it failed to reduce the portfolio's maximum drawdown, because the puts
settle only at quarter-end and the COVID trough had already formed and partially
recovered before the March 31 expiry. This is the result the academic literature
(AQR's skeptical work on tail hedging; the variance risk premium) would lead one
to expect over a predominantly bullish sample, and it is the result we found. The
rest of this note documents how, and where the nuances lie.

## Methodology

The universe is the S&P 500, reconstructed point-in-time at each quarterly
rebalance from Wikipedia's change history so that the backtest holds only names
that were actually in the index on the date in question. Four factors are scored
cross-sectionally as z-scores (higher is better): **value** (trailing-twelve-month
earnings yield), **momentum** (12-1 price momentum), **quality** (a composite of
return on equity, low leverage, and low accruals), and **low volatility** (the
inverse of trailing 252-day realized volatility). Value and quality require
fundamentals, sourced from SimFin; names SimFin does not cover are scored on the
price-based factors alone, with the composite reweighting proportionally. The four
factors are combined with equal (AQR-style published) weights into a single
composite, and the equal-weight top quintile is held and rebalanced quarterly.
Realized one-way turnover is measured at each rebalance and charged 10 bps per
side, so transaction costs reflect names actually traded rather than an assumed
fixed drag.

On top of this equity book we test four hedge overlays. **No hedge** is the raw
factor portfolio. **Always-on puts** rolls a 3-month, 5%-OTM SPY put every quarter
covering 50% of NAV. **Momentum-conditional puts** buys that same put only when
the trailing 6-month SPY return is negative — a rule pre-committed before running
the backtest, never tuned to the sample. **Long strangle** buys both a 5%-OTM put
and a 5%-OTM call each quarter, a long-volatility position whose thesis is that
equity returns have fatter tails than Black-Scholes assumes, so both legs are
systematically underpriced.

Options are priced with a Black-Scholes engine written from scratch (the normal
CDF is built from `math.erf`; no pricing library is used). The implied-vol input
is the VIX scaled by a 1.10 skew multiplier, a fixed empirical correction for
Black-Scholes' tendency to underprice OTM puts; the same multiplier is applied to
both legs of the strangle. Roll mechanics are deliberately simple, with only two
events per quarter: the premium is subtracted from NAV at purchase, and three
months later the option settles for its intrinsic value (zero if it expired
out-of-the-money). This European, expiry-only settlement is a modeling choice we
return to under Limitations — it materially affects the drawdown results. The
risk-free rate is the average 3-month Treasury yield (^IRX) over the period,
1.76%.

## Results

| Variant | Ann. return | Ann. vol | Sharpe | Sortino | Max DD | Premium/yr |
|---|---|---|---|---|---|---|
| No hedge | 10.1% | 16.4% | **0.56** | 0.77 | −38.2% | — |
| Always-on puts | 8.2% | 16.6% | 0.46 | 0.62 | −38.2% | 3.82% |
| Momentum-cond. puts | 8.4% | 16.6% | 0.46 | 0.63 | −38.2% | 1.62% |
| Long strangle | 7.2% | 16.9% | **0.39** | 0.53 | −38.2% | 8.45% |
| SPY buy-and-hold | 13.1% | 17.6% | 0.69 | 0.95 | −33.7% | — |

The first thing to note is the benchmark line: the factor portfolio's 0.56 Sharpe
trailed SPY's 0.69. The 2015–2024 decade was a mega-cap growth regime in which a
diversified value/quality/low-vol tilt was a headwind, and the equal-weight
quintile construction gave up the cap-weighted index's concentration in the
exact names that led the market. That is a finding about the factor book, not the
hedge, and we flag it honestly; the hedge comparison is internal to the factor
book, where every overlay strictly worsened the risk-adjusted return.

Among the hedges, the ordering is intuitive. The two put-only variants land in a
near-tie at 0.46, with the momentum-conditional version a hair ahead (0.4646 vs
0.4551) purely because it sat out of the market in calm quarters and paid less
than half the premium — 1.62% per year against 3.82%. The strangle is decisively
last. It pays roughly double premium (8.45% per year), and although its payoffs
were the largest of any variant in absolute terms, they were nowhere near double,
so the extra call leg was a net drain. Cumulatively, on an NAV indexed to 100, the
always-on puts paid $54.8 of premium and collected $27.6; the momentum-conditional
puts paid $21.1 and collected $0.7; and the strangle paid $113.6 and collected
$78.9. Every hedge spent more than it earned (see
`hedge_cost_vs_payoff.png`).

A useful way to ask whether the hedge added anything beyond simply scaling down
exposure is to regress each hedged book's daily returns on the unhedged book's:

| Variant | Annualized α | t(α) | β | R² |
|---|---|---|---|---|
| Always-on puts | −1.66% | −1.89 | 1.00 | 0.97 |
| Momentum-cond. puts | −1.58% | −2.58 | 1.00 | 0.99 |
| Long strangle | −2.68% | −2.53 | 1.01 | 0.96 |

Two things stand out. The betas are all essentially 1.0, which means the hedges
did not even *de-risk* the book on a day-to-day basis — the hedged portfolios
moved one-for-one with the unhedged one. That is a direct consequence of
expiry-only settlement: between rolls, an unexercised OTM option has no offsetting
daily P&L in this model, so the only thing the hedge does day-to-day is sit there
having already cost its premium. And the alphas are negative across the board, and
statistically significant for the momentum-conditional and strangle variants. The
hedge-adjusted alpha — the brief's headline metric for whether the overlay earns
its keep — is negative for all three. The overlay subtracted return without
subtracting risk.

## Why hedging failed here

The dominant force is the **variance risk premium**: implied volatility, which
prices the options, chronically exceeds subsequently realized volatility. A
systematic *buyer* of options is on the wrong side of that premium on average, and
over a ten-year hold the small per-quarter overpayment compounds into the gap
between $54.8 paid and $27.6 collected. The 1.10 skew multiplier we apply makes
this *harder* for the hedge to clear, not easier, because it raises the premium —
and yet the hedge still loses, which strengthens rather than weakens the
conclusion.

The second force is the **sample**. 2015–2024 was predominantly bullish, with only
two genuine stress events (2020 and 2022) against a backdrop of sharp rallies in
2019, 2021, and 2023–24. Insurance bought continuously but needed twice in a
decade is expensive insurance. A sample that included 2008 would almost certainly
treat the hedge more kindly, and we would not generalize this result to all
regimes.

The third, and most easily overlooked, is the **mechanics of when a put pays**.
The maximum drawdown is identical — −38.2% — for all four variants, including the
hedged ones. This looks paradoxical until you remember that the puts settle only
at quarter-end. The COVID trough formed around March 23, 2020 and had partially
recovered by the March 31 expiry, so the put crystallized a payoff against the
*quarter-end* price, not against the intra-quarter low. The hedge cushioned the
*quarterly return* but never touched the *peak-to-trough drawdown* that an investor
actually lives through. The underwater chart (`drawdown_comparison.png`) shows all
four lines plunging together to the same −38% in March 2020. A hedge that does not
reduce the worst drawdown is failing at the one job most investors buy it for.

Finally, the **momentum-conditional rule backfired in the one crisis it could have
caught**. At the end of 2019 the trailing 6-month SPY return was strongly positive,
so the rule skipped the hedge going into Q1 2020 — and then, mechanically, bought
an expensive put at the March 31 rebalance with the VIX near 53, paying 4.5% of NAV
for protection *after* the crash had already happened. We quantify this in the
crisis table below.

## Kurtosis analysis

The strangle's thesis rests on excess kurtosis: if equity returns have fatter
tails than the normal distribution Black-Scholes assumes, large moves in both
directions occur more often than priced, and a long-volatility position should
profit. The first half of that thesis is empirically true. The factor portfolio's
daily returns are clearly fat-tailed: the average 252-day rolling excess kurtosis
(Fisher convention, where the normal distribution is 0) is **3.2**, and the
rolling series spends almost the entire decade above zero, spiking to 28 around
COVID and to 9–10 in the 2018 and early-2021 vol episodes
(`rolling_kurtosis.png`). The full-sample excess kurtosis of 24 is even larger,
but it is dominated by the single March-2020 crash day and overstates the typical
regime, which is why we report the rolling average as the representative figure.
The daily skewness of −0.9 confirms the tails are also asymmetric to the downside.

The second half of the thesis does not follow, and this is where the analysis has
to be careful. The strangle does not trade daily returns; it trades the *quarterly*
move relative to a 5% strike. So the relevant test, which the brief specifies, is
how often the quarterly return exceeded ±5% versus how often a normal distribution
with the same mean and variance would predict. Over 40 quarters, the portfolio
realized **21** moves beyond ±5%. A matched Gaussian predicts **20.5**. These are
essentially identical — the quarterly tail frequency does *not* materially exceed
the normal benchmark. The reason is subtle but important: the very crash that
fattens the daily tail also inflates the quarterly *variance*, and a 5% threshold
is not far into the tail of a distribution with that much quarterly variance. Fat
tails are a high-frequency, intra-quarter phenomenon here; at the horizon the
strangle actually cares about, they wash out.

Even setting that aside, excess kurtosis existing was never sufficient for the
strangle to win. Over the full backtest the strangle paid **$114** of premium
(NAV=100 scale) and collected **$79** of payoff, for a net loss of **$35**. The
tails were real and the strangle did capture them — it had 22 quarters with a
positive payoff on at least one leg — but the variance risk premium had priced
those tails into the premium and then some. The honest conclusion for question 9
of the brief is therefore two-sided: yes, the returns exhibit meaningful excess
kurtosis at the daily frequency; no, that did not make the strangle profitable,
because the options were overpriced relative to the tail payoffs they delivered,
and because at the quarterly horizon the realized tail frequency was
indistinguishable from Gaussian.

## Low-vol overlap

Because one of the four factors is low volatility and the hedge is downside
protection, the two could be paying for the same thing — buying insurance the
factor tilt already supplies. To test this we re-ran the always-on put hedge on the
full four-factor book and on a three-factor book that drops low-vol and
equal-weights value, momentum, and quality. If the put were redundant with the
low-vol tilt, it would do *less* damage on the four-factor book.

It did not. The put cost the four-factor book **0.108** of Sharpe (0.563 → 0.455)
and the three-factor book **0.087** (0.543 → 0.456) — that is, the hedge hurt
slightly *more* with low-vol present, the opposite of the redundancy prediction.
The reason shows up in the unhedged drawdowns: the four-factor and three-factor
books drew down almost identically in this sample (−38.24% vs −38.30%), so the
low-vol tilt did not actually buy meaningfully less downside here for the put to be
redundant with. On this sample we cannot claim the hedge double-pays for protection
the low-vol factor already provides; the cleaner statement is that neither the
low-vol tilt nor the put did much for the worst drawdown, and the put cost Sharpe
either way.

The strangle's call leg is the upside analogue of the same question, since the
momentum factor already tilts the book toward names that are rallying. Here the
data are more interesting: the call leg paid **$53** over the backtest against the
put leg's **$25** — the call was the *more* productive of the two legs, which makes
sense in a decade with several sharp rallies. So the call leg was not dead weight.
The overlap with momentum is real but partial — a market-wide call re-buys some of
the upside the factor already captures, lowering its marginal value — but the
decisive problem is simply the doubled premium: $79 of combined payoff against $114
of premium. The strangle lost money despite its call leg working.

## Crisis attribution

The two stress windows are where a hedge has to earn back a decade of premium. We
decompose each variant's performance into the equity book's contribution (identical
across variants, taken from the unhedged book), the premium paid on options
purchased in the window, and the payoff received on options that settled in it. All
figures are percent of NAV; equity plus net hedge reconciles to the total return up
to intra-window compounding.

**Q1 2020 (COVID).** The equity book fell 22.4%.

| Variant | Equity | Premium | Payoff | Net hedge | Total |
|---|---|---|---|---|---|
| No hedge | −22.4% | — | — | — | −22.4% |
| Always-on puts | −22.4% | 4.5% | 7.2% | **+2.7%** | −19.0% |
| Momentum-cond. puts | −22.4% | 4.5% | 0.0% | **−4.5%** | −25.9% |
| Long strangle | −22.4% | 9.4% | 7.2% | −2.1% | −23.1% |

This is the hedge's best moment and it is a mixed picture. The always-on puts were
the only variant to come out ahead in the crisis: the put bought cheaply at the end
of 2019 (the VIX was near 14) settled for a 7.2% payoff, against 4.5% of new
premium paid into the panic, for a net +2.7% — and the quarterly loss was cushioned
to −19.0% from −22.4%. But, as noted, even this did not reduce the −38% intra-quarter
trough. The momentum-conditional variant is the cautionary tale: it skipped the
pre-crash hedge entirely (no payoff while the book fell 22%) and then paid 4.5% of
NAV for a put at the March bottom, ending the quarter at −25.9%, *worse* than
holding no hedge at all. The strangle paid the most premium of any variant and,
despite collecting the same 7.2% put payoff, still finished net negative on the
quarter.

**Full-year 2022.** The equity book fell only 4.2% — the value/quality/low-vol tilt
was defensive in the rate shock, so this was barely a drawdown for this portfolio.

| Variant | Equity | Premium | Payoff | Net hedge | Total |
|---|---|---|---|---|---|
| No hedge | −4.2% | — | — | — | −4.2% |
| Always-on puts | −4.2% | 6.3% | 5.6% | −0.7% | −4.6% |
| Momentum-cond. puts | −4.2% | 4.0% | 0.0% | −4.0% | −8.0% |
| Long strangle | −4.2% | 13.9% | 6.8% | −7.1% | −10.7% |

2022 was a *grinding* bear market, not a crash — the rolling kurtosis chart shows
daily kurtosis was actually low through 2022 — and a slow grind is precisely the
environment in which 5%-OTM quarterly options struggle to pay. Every hedge was
net-negative for the year. The always-on puts came closest to breaking even
(−0.7%); the strangle lost 7.1% to the hedge on top of a year the equity book had
already handled well on its own. The momentum-conditional variant again paid for
protection (its 6-month signal turned negative mid-year) without a settlement large
enough to recoup it.

## Limitations

Several caveats cut in different directions, and the most important one cuts
*toward* the hedge. The options are priced with simulated Black-Scholes off the VIX
with a 1.10 skew multiplier; even with that adjustment, simulated costs likely
understate the true bid-ask, slippage, and skew an investor would pay for real
5%-OTM SPY puts, which biases the results modestly *in favor* of the hedge — and
the hedge still lost. The expiry-only, European settlement is a real simplification:
a real hedger could monetize a put intra-quarter near the COVID low, which would
improve the hedge's drawdown profile (though not obviously its full-period Sharpe,
since it would also forgo time value). The factor book carries residual
survivorship bias despite point-in-time reconstruction — roughly 46 delisted
tickers could not be priced and are dropped, which we estimate inflates returns on
the order of 1–2% per year — and SimFin's fundamentals coverage has gaps,
especially for financials, that push some names onto price-only factor scores.
Finally, the sample contains only two stress events, which is thin evidence on
which to judge a tail hedge; the conclusion is specific to this decade.

## What would actually work

The honest negative result here is not an argument that hedging is pointless — it
is an argument against this *particular* construction: a long-only book paying away
the variance risk premium as a systematic option buyer over a bull market. Real
quant equity funds approach the same problem differently. They build long/short
rather than long-only, so the short leg self-funds the hedge and removes market
beta without paying option premium at all. And to the extent they touch options at
all, they tend to be *sellers* of volatility — harvesting the variance risk premium
that worked against us here — rather than buyers. A natural follow-on to this
project would be a long/short factor construction with a structurally short-vol
overlay, which would invert the central headwind of this study. That is a different
project, and this one was worth doing precisely because it establishes, cleanly and
on this sample, why the naive version does not work.

## Conclusion

A systematic options hedge on a long-only factor portfolio reduced risk-adjusted
returns over 2015–2024 under all four constructions tested. The unhedged Sharpe of
0.56 fell to 0.46 (put variants) and 0.39 (strangle); hedge-adjusted alpha was
negative for every overlay; and cumulative premium exceeded cumulative payoff in
every case. The factor portfolio's returns are genuinely fat-tailed at the daily
frequency, but the variance risk premium meant those tails were already priced into
the options, and at the quarterly horizon the strangle trades, the realized tail
frequency was indistinguishable from a normal distribution. The hedge bought real
protection in exactly one quarter — Q1 2020, for the always-on puts — and even then
did not reduce the maximum drawdown, because the puts settle only at expiry. Over a
predominantly bullish decade with two stress events, the premium drag dominated.
The result is consistent with the skeptical strand of the tail-hedging literature,
and it points clearly at what a more promising design — long/short construction,
selling rather than buying volatility — would have to look like.
