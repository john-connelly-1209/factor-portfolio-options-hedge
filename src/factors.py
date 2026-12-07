"""Factor construction for the factor-portfolio project.

Implements the four factors used by the composite score:

* **Momentum** — 12-1 price momentum (12-month return skipping the last month).
* **Value** — trailing-twelve-month earnings yield (TTM net income / market cap).
* **Quality** — composite of ROE, (inverse) debt-to-equity and (inverse)
  accruals.
* **Low-vol** — (inverse) trailing 252-day realized volatility.

Each factor is returned as a cross-sectional z-score where *higher is better*,
so they can be averaged into a composite with the published AQR equal weights.
Value and quality need fundamentals (SimFin); names SimFin does not cover are
simply absent from those factors and score on momentum / low-vol alone.
"""

from __future__ import annotations

from datetime import datetime
from typing import Iterable, Optional, Union

import numpy as np
import pandas as pd

import data

DateLike = Union[str, datetime, pd.Timestamp]

# Published AQR stance: no single factor deserves dominant weight. Equal-weight
# the four; the composite re-weights proportionally when a name is missing one.
FACTOR_WEIGHTS = {"value": 0.25, "momentum": 0.25, "quality": 0.25,
                  "low_vol": 0.25}

# Cap standardized factor scores at +/- this many standard deviations so a
# single name (e.g. a company with near-zero book equity inflating ROE) cannot
# dominate the composite. Applied after z-scoring, in addition to winsorizing
# the raw inputs.
_Z_CLIP = 3.0

# Standard 12-1 momentum: a 12-month formation window, skipping the most recent
# month to avoid the short-term reversal effect. Measured in trading days.
_TRADING_DAYS_PER_MONTH = 21
_LOOKBACK_DAYS = 12 * _TRADING_DAYS_PER_MONTH   # ~252
_SKIP_DAYS = 1 * _TRADING_DAYS_PER_MONTH        # ~21

# Require at least this fraction of the formation window to have valid prices,
# so recently listed names with sparse history are excluded rather than scored
# on noise.
_MIN_COVERAGE = 0.8


def _zscore(series: pd.Series) -> pd.Series:
    """Standardize a series to mean 0 / std 1, ignoring NaNs.

    Returns all-NaN (or all-zero if there is no dispersion) when the input has
    fewer than two valid observations.
    """
    valid = series.dropna()
    if valid.empty:
        return series
    std = valid.std(ddof=0)
    if std == 0 or np.isnan(std):
        return pd.Series(0.0, index=series.index).where(series.notna())
    return (series - valid.mean()) / std


def _winsorize(series: pd.Series, lower: float = 0.01,
               upper: float = 0.99) -> pd.Series:
    """Clip a series to its [lower, upper] quantiles to tame outliers.

    Raw factor inputs (earnings yield, debt ratios, accruals) have heavy tails
    that would otherwise dominate the cross-sectional z-score. Winsorizing before
    standardizing is standard factor hygiene and avoids in-sample tuning.
    """
    valid = series.dropna()
    if valid.empty:
        return series
    lo, hi = valid.quantile(lower), valid.quantile(upper)
    return series.clip(lo, hi)


def _normalize_universe(universe: Optional[Iterable[str]],
                        default: Iterable[str]) -> list[str]:
    """Normalize a universe to a de-duplicated list of ticker symbols."""
    source = default if universe is None else universe
    seen: dict[str, None] = {}
    for t in source:
        seen.setdefault(data.normalize_ticker(t), None)
    return list(seen)


def compute_momentum(prices: pd.DataFrame, date: DateLike) -> pd.Series:
    """Compute cross-sectional 12-1 momentum z-scores as of a given date.

    Momentum is the total return over the 12 months ending one month before
    ``date`` (i.e. the formation window skips the most recent month). The raw
    returns are then cross-sectionally z-scored so the factor is comparable
    across rebalance dates.

    Args:
        prices: Daily price matrix indexed by date with one column per ticker
            (e.g. the output of :func:`data.get_prices`).
        date: The as-of date for the momentum calculation.

    Returns:
        A Series indexed by ticker holding the momentum z-score for each name
        with sufficient price history. Names lacking enough history are dropped.
    """
    as_of = pd.Timestamp(date)
    window = prices.loc[:as_of]
    if window.empty:
        return pd.Series(dtype=float)

    # Formation window: from ~12 months before the as-of date (start) to
    # ~1 month before it (end). The one-month gap is the "skip" that removes
    # short-term reversal. This is the standard P(t-1m) / P(t-12m) - 1 measure.
    end_pos = len(window) - _SKIP_DAYS       # price ~1 month ago
    start_pos = len(window) - _LOOKBACK_DAYS  # price ~12 months ago
    if start_pos < 0:
        return pd.Series(dtype=float)

    formation = window.iloc[start_pos:end_pos]
    start_prices = formation.iloc[0]
    end_prices = formation.iloc[-1]

    coverage = formation.notna().mean()
    eligible = coverage[coverage >= _MIN_COVERAGE].index
    start_prices = start_prices[eligible]
    end_prices = end_prices[eligible]

    valid = (start_prices > 0) & start_prices.notna() & end_prices.notna()
    raw_return = (end_prices[valid] / start_prices[valid]) - 1.0

    return _zscore(raw_return).dropna()


def compute_low_vol(prices: pd.DataFrame, date: DateLike,
                    universe: Optional[Iterable[str]] = None,
                    lookback: int = 252) -> pd.Series:
    """Compute cross-sectional low-volatility z-scores as of ``date``.

    Realized volatility is the standard deviation of trailing daily returns over
    the last ``lookback`` trading days, annualized by sqrt(252). The factor is
    *inverted* (lower vol -> higher score) so that, like the others, higher is
    better. Needs only prices.

    Args:
        prices: Daily price matrix (dates x tickers).
        date: As-of date.
        universe: Optional tickers to restrict to; defaults to all columns.
        lookback: Trailing window length in trading days.

    Returns:
        Series of low-vol z-scores indexed by ticker (names with insufficient
        price history dropped).
    """
    as_of = pd.Timestamp(date)
    window = prices.loc[:as_of]
    if len(window) < 2:
        return pd.Series(dtype=float)

    window = window.iloc[-(lookback + 1):]
    returns = window.pct_change()
    coverage = returns.notna().mean()
    vol = returns.std(ddof=0) * np.sqrt(252)

    eligible = coverage[coverage >= _MIN_COVERAGE].index
    vol = vol[eligible]
    vol = vol[vol > 0]
    uni = set(_normalize_universe(universe, prices.columns))
    vol = vol[vol.index.isin(uni)]

    # Invert: a low realized vol should map to a high score.
    return _zscore(_winsorize(-vol)).dropna()


def compute_value(prices: pd.DataFrame, date: DateLike,
                  universe: Optional[Iterable[str]] = None,
                  fundamentals: Optional[pd.DataFrame] = None) -> pd.Series:
    """Compute cross-sectional value (earnings-yield) z-scores as of ``date``.

    Earnings yield is trailing-twelve-month net income divided by market cap
    (latest price x most recent share count), i.e. an inverse P/E. Higher yield
    means cheaper, which scores higher. Names without fundamentals (e.g. SimFin
    has no coverage) return no score and are simply excluded.

    Args:
        prices: Daily price matrix (dates x tickers).
        date: As-of date; fundamentals respect publish-date lag.
        universe: Optional tickers to restrict to.
        fundamentals: Optional pre-built panel from
            :func:`data.get_fundamentals_frame`; fetched if omitted.

    Returns:
        Series of value z-scores indexed by ticker.
    """
    as_of = pd.Timestamp(date)
    uni = _normalize_universe(universe, prices.columns)
    if fundamentals is None:
        fundamentals = data.get_fundamentals_frame(uni, as_of)
    if fundamentals.empty:
        return pd.Series(dtype=float)

    window = prices.loc[:as_of]
    if window.empty:
        return pd.Series(dtype=float)
    last_price = window.ffill().iloc[-1]

    f = fundamentals
    market_cap = last_price.reindex(f.index) * f["shares"]
    earnings_yield = f["ttm_net_income"] / market_cap
    earnings_yield = earnings_yield[market_cap > 0]

    return _zscore(_winsorize(earnings_yield)).dropna()


def compute_quality(date: DateLike,
                    universe: Optional[Iterable[str]] = None,
                    fundamentals: Optional[pd.DataFrame] = None) -> pd.Series:
    """Compute cross-sectional quality z-scores as of ``date``.

    Quality is the average of three cross-sectionally z-scored sub-metrics:

    * ROE = TTM net income / book equity (higher better),
    * Debt-to-equity = total liabilities / book equity (inverted, lower better),
    * Accruals = (TTM net income - TTM operating cash flow) / total assets
      (inverted, lower better).

    A name is scored on whichever sub-metrics are available (it does not need all
    three). The averaged composite is re-standardized so it shares the z-score
    scale of the other factors.

    Args:
        date: As-of date; fundamentals respect publish-date lag.
        universe: Optional tickers to restrict to.
        fundamentals: Optional pre-built fundamentals panel; fetched if omitted.

    Returns:
        Series of quality z-scores indexed by ticker.
    """
    if fundamentals is None:
        uni = _normalize_universe(universe, [])
        fundamentals = data.get_fundamentals_frame(uni, date)
    if fundamentals.empty:
        return pd.Series(dtype=float)

    f = fundamentals
    equity = f["book_equity"].where(f["book_equity"] > 0)
    assets = f["total_assets"].where(f["total_assets"] > 0)

    roe = f["ttm_net_income"] / equity
    debt_to_equity = f["total_liabilities"] / equity
    accruals = (f["ttm_net_income"] - f["ttm_ocf"]) / assets

    z_roe = _zscore(_winsorize(roe))
    z_de = _zscore(_winsorize(debt_to_equity))
    z_accruals = _zscore(_winsorize(accruals))

    # Invert D/E and accruals so higher is better, then average available metrics.
    subs = pd.concat([z_roe, -z_de, -z_accruals], axis=1)
    composite = subs.mean(axis=1, skipna=True)
    return _zscore(composite).dropna()


def compute_factor_panel(prices: pd.DataFrame, date: DateLike,
                         universe: Optional[Iterable[str]] = None,
                         fundamentals: Optional[pd.DataFrame] = None
                         ) -> pd.DataFrame:
    """Compute all four factor z-scores for a universe as of ``date``.

    Args:
        prices: Daily price matrix (dates x tickers).
        date: As-of date.
        universe: Tickers to score; defaults to all price columns.
        fundamentals: Optional pre-built fundamentals panel (shared across the
            value and quality factors to avoid a double fetch).

    Returns:
        DataFrame indexed by ticker with columns ``value``, ``momentum``,
        ``quality`` and ``low_vol``. Missing scores are NaN.
    """
    uni = _normalize_universe(universe, prices.columns)
    if fundamentals is None:
        fundamentals = data.get_fundamentals_frame(uni, date)

    momentum = compute_momentum(prices, date)
    low_vol = compute_low_vol(prices, date, uni)
    value = compute_value(prices, date, uni, fundamentals)
    quality = compute_quality(date, uni, fundamentals)

    panel = pd.DataFrame(
        {"value": value, "momentum": momentum,
         "quality": quality, "low_vol": low_vol},
        index=pd.Index(uni, name="ticker"),
    )
    # Cap extreme standardized scores so no single name dominates the composite.
    return panel.clip(-_Z_CLIP, _Z_CLIP)


def compute_composite_score(prices: pd.DataFrame,
                            fundamentals: Optional[pd.DataFrame],
                            date: DateLike,
                            universe: Optional[Iterable[str]] = None,
                            weights: Optional[dict] = None) -> pd.Series:
    """Combine the four factor z-scores into a composite as of ``date``.

    Uses the published AQR-style equal weights (0.25 each). When a name is
    missing one or more factor scores, the composite is computed from the
    available factors and the weights are renormalized proportionally — e.g. a
    bank with no value or quality score gets 0.5*momentum + 0.5*low_vol.

    Args:
        prices: Daily price matrix (dates x tickers).
        fundamentals: Optional pre-built fundamentals panel; fetched if omitted.
        date: As-of date.
        universe: Tickers to score; defaults to all price columns.
        weights: Optional factor-weight overrides (keys: value, momentum,
            quality, low_vol).

    Returns:
        Series of composite z-scores indexed by ticker (names with no factor
        scores at all are dropped).
    """
    weights = weights or FACTOR_WEIGHTS
    panel = compute_factor_panel(prices, date, universe, fundamentals)
    w = pd.Series(weights).reindex(panel.columns).fillna(0.0)

    weighted = panel.mul(w, axis=1).sum(axis=1, skipna=True)
    available_weight = panel.notna().mul(w, axis=1).sum(axis=1)
    composite = weighted / available_weight.where(available_weight > 0)
    return composite.dropna()
