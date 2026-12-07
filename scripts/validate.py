"""Week 1 proof-of-concept validation.

Runs five checks end-to-end against the data layer and the momentum factor:

1. Reconstruct S&P 500 membership for 2020-01-01 and print the count.
2. Pull prices for those names (2019-2020) and report coverage.
3. Pull SimFin fundamentals for five sample tickers as of 2020-01-01.
4. Compute momentum z-scores for the universe and print the top/bottom 10.
5. Pull VIX and ^IRX for 2019-2020 and print summary stats.

Run from the repo root:  python scripts/validate.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# Make ``src`` importable when run as a plain script.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

import data  # noqa: E402
import factors  # noqa: E402

AS_OF = "2020-01-01"
PRICE_START = "2019-01-01"
PRICE_END = "2020-12-31"
# Momentum as of 2020-01-01 needs ~12 months of prior history, so we pull from
# late 2018 to give the formation window comfortable margin. Check 2 still
# reports coverage on the requested 2019-2020 window.
HISTORY_START = "2018-10-01"
SAMPLE_TICKERS = ["AAPL", "MSFT", "JNJ", "JPM", "XOM"]


def _header(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def check_constituents() -> list[str]:
    """Check 1: reconstruct point-in-time membership for the as-of date."""
    _header(f"CHECK 1 — S&P 500 constituents as of {AS_OF}")
    members = data.get_sp500_constituents(AS_OF)
    print(f"Reconstructed membership count: {len(members)} "
          f"(expected ~500; not exactly 500 due to change timing)")
    print(f"First 10: {members[:10]}")
    status = "PASS" if 480 <= len(members) <= 520 else "WARN"
    print(f"[{status}]")
    return members


def check_prices(tickers: list[str]) -> pd.DataFrame:
    """Check 2: pull prices and report full/partial/missing coverage.

    Returns the full matrix (from HISTORY_START) so the momentum check has
    enough history; coverage is reported on the requested 2019-2020 window.
    """
    _header(f"CHECK 2 — Prices {PRICE_START} to {PRICE_END}")
    prices = data.get_prices(tickers, HISTORY_START, PRICE_END)
    window = prices.loc[PRICE_START:PRICE_END]
    n_dates = len(window.index)
    print(f"Price matrix shape (full, from {HISTORY_START}): {prices.shape} "
          f"(dates x tickers)")
    print(f"Coverage window {PRICE_START}..{PRICE_END}: {window.shape}")

    requested = len(tickers)
    # Coverage is measured per requested ticker. A name absent from the matrix
    # OR present but all-NaN counts as missing — the latter happens for names
    # delisted since 2020, which yfinance no longer serves (a survivorship gap).
    coverage = pd.Series(
        {t: (window[t].notna().mean() if t in window.columns else 0.0)
         for t in tickers}
    )
    full = coverage[coverage >= 0.99].index
    partial = coverage[(coverage > 0) & (coverage < 0.99)].index
    missing = coverage[coverage == 0].index

    print(f"Trading days in range: {n_dates}")
    print(f"Full data (>=99% of days):  {len(full):3d} "
          f"({len(full)/requested:5.1%})")
    print(f"Partial data:               {len(partial):3d} "
          f"({len(partial)/requested:5.1%})")
    print(f"Missing entirely:           {len(missing):3d} "
          f"({len(missing)/requested:5.1%})  "
          f"<- mostly names delisted since 2020")
    if len(missing):
        print(f"Missing tickers (first 15): {list(missing[:15])}")
    status = "PASS" if len(full) >= 0.85 * requested else "WARN"
    print(f"[{status}]")
    return prices


def check_fundamentals() -> None:
    """Check 3: pull fundamentals for the sample tickers as of the as-of date."""
    _header(f"CHECK 3 — Fundamentals as of {AS_OF}")
    n_ok = 0
    for ticker in SAMPLE_TICKERS:
        fund = data.get_fundamentals(ticker, AS_OF)
        if not fund:
            print(f"\n{ticker}: NO DATA")
            continue
        n_ok += 1
        source = fund.get("source", "?")
        report_date = fund.get("report_date")
        publish_date = fund.get("publish_date")
        fields = [k for k in fund
                  if k not in {"report_date", "publish_date", "source"}]
        print(f"\n{ticker}: source={source}, report_date={report_date}, "
              f"publish_date={publish_date}")
        print(f"  {len(fields)} fields available; sample: {fields[:8]}")

    if n_ok == len(SAMPLE_TICKERS):
        print("\n[PASS]")
    else:
        print(f"\n[WARN] {n_ok}/{len(SAMPLE_TICKERS)} tickers returned data.")
        print("  SimFin's anonymous 'free' access was deprecated; historical "
              "fundamentals\n  as of 2020 need a (free) SIMFIN_API_KEY. yfinance "
              "only carries ~5 recent\n  years, so it cannot fill 2020. "
              "Fundamentals are first used in Week 2.")


def check_momentum(prices: pd.DataFrame) -> None:
    """Check 4: compute momentum and print the top/bottom 10 names."""
    _header(f"CHECK 4 — Momentum z-scores as of {AS_OF}")
    mom = factors.compute_momentum(prices, AS_OF)
    print(f"Scored {len(mom)} tickers; "
          f"mean={mom.mean():.3f}, std={mom.std():.3f}, "
          f"NaNs={mom.isna().sum()}")
    print("\nTop 10 (strongest momentum):")
    print(mom.sort_values(ascending=False).head(10).to_string())
    print("\nBottom 10 (weakest momentum):")
    print(mom.sort_values().head(10).to_string())
    status = "PASS" if len(mom) > 100 and mom.notna().any() else "WARN"
    print(f"\n[{status}]")


def check_vix_and_rates() -> None:
    """Check 5: pull VIX and the risk-free rate and print summary stats."""
    _header("CHECK 5 — VIX and risk-free rate (^IRX), 2019-2020")
    vix = data.get_vix(PRICE_START, PRICE_END)
    rf = data.get_risk_free_rate(PRICE_START, PRICE_END)

    print(f"VIX     ({len(vix)} obs): "
          f"mean={vix.mean():.2f}, min={vix.min():.2f}, max={vix.max():.2f}")
    print(f"RF rate ({len(rf)} obs): "
          f"mean={rf.mean():.4%}, min={rf.min():.4%}, max={rf.max():.4%}")
    status = "PASS" if len(vix) > 200 and len(rf) > 200 else "WARN"
    print(f"[{status}]")


def main() -> None:
    members = check_constituents()
    prices = check_prices(members)
    check_fundamentals()
    check_momentum(prices)
    check_vix_and_rates()
    _header("ALL CHECKS COMPLETE")


if __name__ == "__main__":
    main()
