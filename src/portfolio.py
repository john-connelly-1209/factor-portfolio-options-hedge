"""Quintile portfolio construction and turnover measurement.

Given composite factor scores, select the top-quintile equal-weight portfolio
and measure the realized turnover between successive rebalances. Turnover feeds
the backtest's transaction-cost accounting, so it is measured on actual names
traded rather than assumed.
"""

from __future__ import annotations

from datetime import datetime
from typing import Iterable, Union

import pandas as pd

DateLike = Union[str, datetime, pd.Timestamp]

# Quarterly rebalance happens at the last trading day of these calendar months.
_REBALANCE_MONTHS = (3, 6, 9, 12)


def select_portfolio(composite_scores: pd.Series,
                     n_quintile: int = 5) -> list[str]:
    """Select the top quintile (highest composite scores) as an equal-weight set.

    Args:
        composite_scores: Composite z-scores indexed by ticker.
        n_quintile: Number of buckets; 5 selects the top 20%.

    Returns:
        The list of tickers in the top quintile, ordered best score first.
    """
    scores = composite_scores.dropna()
    if scores.empty:
        return []
    n_hold = max(1, round(len(scores) / n_quintile))
    return scores.sort_values(ascending=False).head(n_hold).index.tolist()


def compute_turnover(old_holdings: Iterable[str],
                     new_holdings: Iterable[str]) -> float:
    """One-way turnover between two equal-weight portfolios, as a fraction.

    Turnover = (names entering + names exiting) / (2 x average portfolio size).
    For equal-weight books of equal size this equals one-half the sum of
    absolute weight changes (the standard one-way turnover). The first rebalance
    (no prior holdings) returns 1.0 — the whole book is bought.

    Args:
        old_holdings: Tickers held before the rebalance.
        new_holdings: Tickers held after the rebalance.

    Returns:
        One-way turnover as a fraction of portfolio value (0.0–1.0).
    """
    old, new = set(old_holdings), set(new_holdings)
    if not old and not new:
        return 0.0
    entering = len(new - old)
    exiting = len(old - new)
    avg_size = (len(old) + len(new)) / 2
    if avg_size == 0:
        return 0.0
    return (entering + exiting) / (2 * avg_size)


def quarterly_rebalance_dates(trading_days: pd.DatetimeIndex,
                              start: DateLike, end: DateLike) -> list[pd.Timestamp]:
    """Return the last trading day of each March/June/September/December in range.

    Args:
        trading_days: A sorted DatetimeIndex of available trading days (e.g. a
            price matrix's index), used so rebalance dates land on real sessions.
        start: First date (inclusive).
        end: Last date (inclusive).

    Returns:
        A sorted list of quarter-end rebalance Timestamps.
    """
    idx = pd.DatetimeIndex(trading_days).sort_values()
    idx = idx[(idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end))]
    if idx.empty:
        return []
    grouped = pd.Series(idx, index=idx).groupby([idx.year, idx.month]).max()
    dates = [ts for (year, month), ts in grouped.items()
             if month in _REBALANCE_MONTHS]
    return sorted(dates)


def equal_weights(holdings: Iterable[str]) -> pd.Series:
    """Return an equal-weight vector (summing to 1) over the given holdings."""
    names = list(holdings)
    if not names:
        return pd.Series(dtype=float)
    return pd.Series(1.0 / len(names), index=names)
