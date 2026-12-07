"""Day-by-day backtest engine for the factor portfolio.

The engine reconstructs point-in-time S&P 500 membership at each quarterly
rebalance, scores the four factors, forms an equal-weight top-quintile
portfolio, charges realized-turnover transaction costs, and compounds daily
equal-weight returns between rebalances. SPY buy-and-hold is tracked as the
benchmark. Factor scores are cached to ``data/factor_scores.parquet`` so re-runs
skip the scoring pass.

On top of the equity P&L the engine layers an **options hedge overlay**, one of
four variants (``'none'``, ``'always_on'``, ``'momentum_conditional'``,
``'strangle'``). Hedges follow the project brief's clean two-events-per-quarter
model: a 3-month SPY option (or strangle) is bought at each rebalance, its
premium subtracted from NAV; three months later at the next rebalance it expires
and its intrinsic value is added back. See :mod:`options` for the pricing and
hedge-construction logic; this module handles the roll accounting and logging.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

import data
import factors
import options
import portfolio

logger = logging.getLogger(__name__)

DateLike = Union[str, datetime, pd.Timestamp]

_REPO_ROOT = Path(__file__).resolve().parent.parent
_FACTOR_CACHE = _REPO_ROOT / "data" / "factor_scores.parquet"

# Trailing-window length for the momentum-conditional hedge rule: 6 months of
# trading sessions (~126 days). Pre-committed — do not tune to the sample.
_MOMENTUM_LOOKBACK = 126

# Transaction cost: 10 bps each way, charged on one-way turnover. A round trip
# (sell the exiting names, buy the entering names) is therefore 20 bps applied
# to the turnover fraction of NAV.
_COST_PER_SIDE = 0.0010
_ROUND_TRIP_COST = 2 * _COST_PER_SIDE

# Trading days per year, for annualizing returns and volatility.
_TRADING_DAYS = 252


# --------------------------------------------------------------------------- #
# Performance metrics
# --------------------------------------------------------------------------- #
def annualized_return(nav: pd.Series) -> float:
    """Compound annual growth rate of a NAV series."""
    nav = nav.dropna()
    if len(nav) < 2:
        return float("nan")
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    if years <= 0:
        return float("nan")
    return (nav.iloc[-1] / nav.iloc[0]) ** (1 / years) - 1


def annualized_volatility(nav: pd.Series) -> float:
    """Annualized standard deviation of daily NAV returns."""
    returns = nav.pct_change().dropna()
    if returns.empty:
        return float("nan")
    return returns.std(ddof=0) * np.sqrt(_TRADING_DAYS)


def sharpe_ratio(nav: pd.Series, risk_free_annual: float) -> float:
    """Annualized Sharpe ratio using a constant annual risk-free rate."""
    returns = nav.pct_change().dropna()
    if returns.empty or returns.std(ddof=0) == 0:
        return float("nan")
    excess = returns - risk_free_annual / _TRADING_DAYS
    return excess.mean() / returns.std(ddof=0) * np.sqrt(_TRADING_DAYS)


def sortino_ratio(nav: pd.Series, risk_free_annual: float) -> float:
    """Annualized Sortino ratio: excess return over downside deviation only.

    Downside deviation uses the root-mean-square of the negative daily excess
    returns (below a zero-excess target), annualized by ``√252``. This is where
    a hedge should help — it cuts the left tail without touching upside vol.
    """
    returns = nav.pct_change().dropna()
    if returns.empty:
        return float("nan")
    excess = returns - risk_free_annual / _TRADING_DAYS
    downside = excess.clip(upper=0.0)
    downside_dev = np.sqrt((downside ** 2).mean())
    if downside_dev == 0:
        return float("nan")
    return excess.mean() / downside_dev * np.sqrt(_TRADING_DAYS)


def max_drawdown(nav: pd.Series) -> float:
    """Largest peak-to-trough decline of a NAV series (a negative number)."""
    nav = nav.dropna()
    if nav.empty:
        return float("nan")
    running_max = nav.cummax()
    return (nav / running_max - 1).min()


# --------------------------------------------------------------------------- #
# Factor scoring (with on-disk cache)
# --------------------------------------------------------------------------- #
def _load_factor_cache() -> dict[pd.Timestamp, pd.DataFrame]:
    """Load cached per-date factor panels keyed by rebalance date."""
    if not _FACTOR_CACHE.exists():
        return {}
    cached = pd.read_parquet(_FACTOR_CACHE)
    return {date: grp.droplevel("date")
            for date, grp in cached.groupby(level="date")}


def _save_factor_cache(panels: dict[pd.Timestamp, pd.DataFrame]) -> None:
    """Persist per-date factor panels to one tidy parquet file."""
    if not panels:
        return
    frames = []
    for date, panel in panels.items():
        tagged = panel.copy()
        tagged.index = tagged.index.set_names("ticker")
        tagged["date"] = pd.Timestamp(date)
        frames.append(tagged.set_index("date", append=True))
    combined = pd.concat(frames).reorder_levels(["date", "ticker"]).sort_index()
    _FACTOR_CACHE.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(_FACTOR_CACHE)


def _score_rebalances(prices: pd.DataFrame,
                      universe_by_date: dict[pd.Timestamp, list[str]],
                      use_cache: bool = True
                      ) -> dict[pd.Timestamp, pd.DataFrame]:
    """Compute (or load) the four-factor panel for every rebalance date.

    Returns a dict mapping each rebalance date to its factor panel (columns
    value, momentum, quality, low_vol). Results are cached to parquet so
    subsequent runs skip the scoring pass.
    """
    cache = _load_factor_cache() if use_cache else {}
    panels: dict[pd.Timestamp, pd.DataFrame] = {}
    dates = sorted(universe_by_date)
    for i, date in enumerate(dates, 1):
        if date in cache:
            panels[date] = cache[date]
            continue
        logger.info("Scoring factors %d/%d for rebalance %s ...",
                    i, len(dates), date.date())
        panels[date] = factors.compute_factor_panel(
            prices, date, universe_by_date[date])
    if use_cache and any(d not in cache for d in dates):
        merged = {**cache, **panels}
        _save_factor_cache(merged)
    return panels


def _investable_universe(prices: pd.DataFrame, names: list[str],
                         date: DateLike, recent_sessions: int = 5) -> list[str]:
    """Names from ``names`` that have a valid close in the days up to ``date``.

    A constituent with no recent price (acquired/delisted, or not yet trading)
    is not investable, so it is excluded from scoring and selection.
    """
    window = prices.loc[:pd.Timestamp(date)]
    if window.empty:
        return []
    tail = window.tail(recent_sessions)
    priceable = set(tail.columns[tail.notna().any()])
    return [t for t in names if t in priceable]


def _composite_from_panel(panel: pd.DataFrame,
                          weights: Optional[dict] = None) -> pd.Series:
    """Proportionally-reweighted composite z-score from a factor panel."""
    weights = weights or factors.FACTOR_WEIGHTS
    w = pd.Series(weights).reindex(panel.columns).fillna(0.0)
    weighted = panel.mul(w, axis=1).sum(axis=1, skipna=True)
    available = panel.notna().mul(w, axis=1).sum(axis=1)
    return (weighted / available.where(available > 0)).dropna()


# --------------------------------------------------------------------------- #
# Backtest
# --------------------------------------------------------------------------- #
def run_backtest(start: DateLike = "2015-01-01", end: DateLike = "2024-12-31",
                 hedge_variant: str = "none", n_quintile: int = 5,
                 coverage: float = options.DEFAULT_COVERAGE,
                 use_cache: bool = True,
                 weights: Optional[dict] = None,
                 short_gross: float = 0.0,
                 vol_overlay: bool = False) -> pd.DataFrame:
    """Run the daily backtest of the equal-weight top-quintile factor portfolio.

    Args:
        start: First date of the backtest (NAV starts at 100 here).
        end: Last date of the backtest.
        hedge_variant: One of ``'none'`` (unhedged), ``'always_on'`` (roll 5%
            OTM puts every quarter), ``'momentum_conditional'`` (puts only when
            trailing 6-month SPY return < 0), or ``'strangle'`` (5% OTM put +
            call every quarter).
        n_quintile: Quintile bucketing for selection (5 = top 20%).
        coverage: Fraction of NAV the hedge notional covers (0.50 = half).
        use_cache: Use/refresh the on-disk factor-score cache.
        short_gross: Short-leg gross exposure as a fraction of NAV. ``0.0``
            (default) is the long-only path — when zero, none of the short-leg
            code runs and the result is byte-for-byte identical to the original
            long-only backtest. ``0.50`` is Variant 2 (100/50, net +50%); ``1.00``
            is Variant 3 (100/100, market-neutral). The short book is the bottom
            quintile of the *same* composite score (``shorting.select_short_book``),
            equal-weight, rebalanced on the same quarterly dates as the long book;
            it accrues a 50 bps/yr borrow fee and an ``^IRX`` rebate daily and
            pays the same 10 bps each-way cost on its turnover. See
            :mod:`shorting` for the proven sign contract and carry primitives.
        vol_overlay: When True, layer the variance-risk-premium sleeve on top of
            the equity book (Variant 4 = ``short_gross=0.50`` + this flag). The
            sleeve sells a 1-month 5% OTM SPY strangle at each month-end roll
            (``VIX < 25`` filter), sized at 10% of NAV per side, cash-settling at
            the next roll. Premium is received at sell, intrinsic paid at settle;
            the monthly ``vol_net_pnl`` is tracked separately and folded into the
            combined NAV. Default ``False`` -> none of the sleeve code runs and
            the result is identical to the no-sleeve path. See :mod:`vol_overlay`.
        weights: Optional factor-weight overrides (keys ``value``, ``momentum``,
            ``quality``, ``low_vol``). Defaults to the equal AQR weights. Used by
            the low-vol overlap analysis to score a three-factor (no low-vol)
            book by setting the ``low_vol`` weight to zero — the factor panel is
            unchanged, so this reuses the same cached scores and only reweights
            the composite.

    Returns:
        A DataFrame indexed by date with columns ``nav_factor_portfolio``,
        ``nav_spy``, ``turnover``, ``transaction_cost`` and ``n_holdings``
        (the last three populated only on rebalance dates). Summary figures are
        attached on ``.attrs``: ``avg_quarterly_turnover``,
        ``total_transaction_costs``, ``rebalance_dates``, ``hedge_variant`` and
        (for hedged variants) ``hedge_log`` (a per-quarter DataFrame),
        ``total_hedge_cost``, ``total_hedge_payoff``, ``n_quarters_active``,
        ``n_quarters_with_payoff`` and ``avg_premium_drag_per_year``. When
        ``short_gross > 0`` the frame also carries per-day short-leg columns
        (``short_notional``, ``short_book_return``, ``short_pnl``,
        ``borrow_cost``, ``short_rebate``, ``net_carry``, ``n_short_holdings``,
        ``short_turnover``, ``short_transaction_cost``, ``gross_exposure_pct``,
        ``net_exposure_pct``) and ``.attrs`` for the short book
        (``short_gross``, ``total_borrow_cost``, ``total_short_rebate``,
        ``total_net_carry``, ``total_short_transaction_costs``,
        ``avg_short_quarterly_turnover``, ``avg_net_exposure``,
        ``avg_gross_exposure``, ``short_holdings_by_date``).
    """
    if hedge_variant not in options._VARIANTS:
        raise ValueError(
            f"hedge_variant={hedge_variant!r} must be one of {options._VARIANTS}")
    if short_gross < 0:
        raise ValueError(f"short_gross={short_gross!r} must be >= 0")

    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    # Pull enough history before the start for the 12-month factor windows.
    price_start = start_ts - pd.DateOffset(months=15)

    # Benchmark + trading calendar. VIX and the risk-free rate price the hedge.
    logger.info("Fetching SPY benchmark and trading calendar ...")
    spy = data.get_prices(["SPY"], price_start, end_ts)["SPY"].dropna()
    calendar = spy.loc[start_ts:end_ts].index
    hedged = hedge_variant != "none"
    shorted = short_gross > 0.0
    vol_on = bool(vol_overlay)
    if shorted:
        import shorting  # new module; only needed when the short leg is active.
    if vol_on:
        import vol_overlay as volsleeve  # short-strangle sleeve (Variant 4).
    # VIX prices both the options hedge and the vol sleeve's strangle.
    if hedged or vol_on:
        vix = data.get_vix(price_start, end_ts).reindex(spy.index).ffill()
    # The short rebate, the hedge, and the sleeve all need the daily risk-free.
    if hedged or shorted or vol_on:
        rf_series = data.get_risk_free_rate(
            price_start, end_ts).reindex(spy.index).ffill()

    # Rebalance dates: an initial formation on the first session so the book is
    # invested from day one, then each quarter-end (Mar/Jun/Sep/Dec).
    quarter_ends = portfolio.quarterly_rebalance_dates(calendar, start_ts, end_ts)
    rebalance_dates = sorted({calendar[0], *quarter_ends})

    # Point-in-time universe at each rebalance, then one batched price pull.
    raw_universe = {d: data.get_sp500_constituents(d) for d in rebalance_dates}
    all_tickers = sorted({t for names in raw_universe.values() for t in names})
    logger.info("Universe spans %d unique tickers across %d rebalances; "
                "fetching prices ...", len(all_tickers), len(rebalance_dates))
    prices = data.get_prices(all_tickers, price_start, end_ts)

    # Restrict each rebalance universe to names we can actually price as of that
    # date — you cannot hold (or earn the return of) a name with no price series.
    # This drops acquired/delisted constituents yfinance no longer serves; the
    # residual survivorship gap is acknowledged in the writeup.
    universe_by_date = {d: _investable_universe(prices, raw_universe[d], d)
                        for d in rebalance_dates}

    # Score factors and build the selected portfolio at each rebalance.
    panels = _score_rebalances(prices, universe_by_date, use_cache=use_cache)
    holdings_by_date: dict[pd.Timestamp, list[str]] = {}
    short_holdings_by_date: dict[pd.Timestamp, list[str]] = {}
    for date in rebalance_dates:
        composite = _composite_from_panel(panels[date], weights)
        holdings_by_date[date] = portfolio.select_portfolio(composite, n_quintile)
        # Short book = bottom quintile of the SAME composite (mirror of the long
        # selection). Disjoint from the long book; long path is unchanged.
        if shorted:
            short_holdings_by_date[date] = shorting.select_short_book(
                composite, n_quintile)

    returns = prices.pct_change()
    spy_returns = spy.pct_change()

    nav = 100.0
    spy_nav = 100.0
    current_holdings: list[str] = []
    rebalance_set = set(rebalance_dates)
    final_rebalance = rebalance_dates[-1]

    # Vol sleeve rolls monthly (independent of the quarterly equity rebalance).
    # No strangle is sold at the final roll: it could not be settled inside the
    # window, so its premium would be a phantom credit with no offsetting payout.
    vol_roll_dates = (volsleeve.monthly_roll_dates(calendar, start_ts, end_ts)
                      if vol_on else [])
    vol_roll_set = set(vol_roll_dates)
    final_vol_roll = vol_roll_dates[-1] if vol_roll_dates else None

    records: list[dict] = []
    total_costs = 0.0
    turnovers: list[tuple[pd.Timestamp, float]] = []

    # Short-leg state (all inert when short_gross == 0).
    current_short_holdings: list[str] = []
    total_short_costs = 0.0
    total_borrow = 0.0
    total_rebate = 0.0
    short_turnovers: list[tuple[pd.Timestamp, float]] = []

    # Hedge state. ``active_hedge`` holds the option(s) bought at the previous
    # rebalance, awaiting settlement at the next one. ``hedge_log`` collects one
    # row per rebalance purchase opportunity (active or skipped). A hedge bought
    # at the final rebalance is not purchased at all: it could not be held to its
    # 3-month expiry inside the backtest window, so charging its premium would be
    # a phantom drag with no offsetting settlement.
    active_hedge: Optional[dict] = None
    hedge_log: list[dict] = []

    # Vol-sleeve state (all inert when vol_overlay is False). ``active_strangle``
    # is the position sold at the previous monthly roll, awaiting settlement.
    active_strangle: Optional[dict] = None
    vol_pnl_records: list[dict] = []
    total_vol_premium = 0.0
    total_vol_intrinsic = 0.0
    vol_months_active = 0
    vol_months_flat = 0

    for day in calendar:
        # Equity at the open: the base the short book is sized against, captured
        # before today's P&L so long and short P&L size off the same NAV.
        equity_base = nav

        # 1) Earn the day's return on the holdings in force at the open.
        if current_holdings:
            day_returns = returns.loc[day, current_holdings].dropna()
            if not day_returns.empty:
                nav *= 1 + day_returns.mean()
        spy_ret = spy_returns.get(day, np.nan)
        if pd.notna(spy_ret):
            spy_nav *= 1 + spy_ret

        # 1b) Short leg: price P&L plus daily borrow/rebate carry on the short
        #     notional (sized off the open-equity base). A short held name with
        #     no price today is excluded from the equal-weight average -- i.e.
        #     held at its last available close (the conservative delisted-short
        #     convention from the brief; bankruptcies-while-short are not booked
        #     as wins). All terms are exactly 0 when short_gross == 0.
        short_notional_today = 0.0
        short_ret = 0.0
        short_pnl = 0.0
        borrow_today = 0.0
        rebate_today = 0.0
        net_carry_today = 0.0
        if shorted and current_short_holdings:
            short_notional_today = shorting.short_notional(equity_base, short_gross)
            short_ret = shorting.short_book_daily_return(
                returns.loc[day], current_short_holdings)
            short_pnl = short_notional_today * short_ret
            rf_today = float(rf_series.loc[day])
            borrow_today = shorting.daily_borrow_cost(short_notional_today)
            rebate_today = shorting.daily_short_rebate(short_notional_today, rf_today)
            net_carry_today = rebate_today - borrow_today
            nav += short_pnl + net_carry_today
            total_borrow += borrow_today
            total_rebate += rebate_today

        turnover = np.nan
        cost = np.nan
        short_turnover = np.nan
        short_cost = np.nan
        vol_cash_today = 0.0
        vol_net_pnl_today = np.nan
        n_holdings = len(current_holdings)

        if day in rebalance_set:
            spy_price = float(spy.loc[day])

            # 2a) Settle any option expiring now (3 months after purchase):
            #     collect intrinsic value if ITM, else zero, and book it to NAV.
            if active_hedge is not None:
                units = active_hedge["units"]
                put_payoff = options.put_payoff_at_expiry(
                    spy_price, active_hedge["put_strike"]) * units
                call_payoff = 0.0
                if active_hedge["call_strike"] is not None:
                    call_payoff = options.call_payoff_at_expiry(
                        spy_price, active_hedge["call_strike"]) * units
                total_payoff = put_payoff + call_payoff
                nav += total_payoff
                entry = active_hedge["log_entry"]
                entry.update(expiry_date=day, spy_at_expiry=spy_price,
                             put_payoff=put_payoff, call_payoff=call_payoff,
                             total_payoff=total_payoff,
                             net_pnl=total_payoff - entry["total_premium"])
                active_hedge = None

            # 2b) Switch holdings and pay equity turnover cost (unchanged).
            new_holdings = holdings_by_date[day]
            turnover = portfolio.compute_turnover(current_holdings, new_holdings)
            cost = nav * _ROUND_TRIP_COST * turnover
            nav -= cost
            total_costs += cost
            turnovers.append((day, turnover))
            current_holdings = new_holdings
            n_holdings = len(new_holdings)

            # 2b') Switch the short book and pay the same 10 bps each-way cost on
            #      its traded notional (short_gross x NAV). Mirror of the long
            #      turnover charge above; runs only when the short leg is active.
            if shorted:
                new_short = short_holdings_by_date[day]
                short_turnover = portfolio.compute_turnover(
                    current_short_holdings, new_short)
                short_cost = (shorting.short_notional(nav, short_gross)
                              * _ROUND_TRIP_COST * short_turnover)
                nav -= short_cost
                total_short_costs += short_cost
                short_turnovers.append((day, short_turnover))
                current_short_holdings = new_short

            # 2c) Buy this quarter's hedge (every rebalance but the last).
            if hedged and day != final_rebalance:
                trailing_6m = _trailing_return(spy, day, _MOMENTUM_LOOKBACK)
                hedge = options.compute_hedge(
                    variant=hedge_variant, spy_price=spy_price,
                    vix=float(vix.loc[day]), risk_free_rate=float(rf_series.loc[day]),
                    trailing_6m_spy_return=trailing_6m, portfolio_nav=nav,
                    coverage=coverage)
                entry = {
                    "purchase_date": day, "hedge_active": hedge is not None,
                    "trailing_6m_spy_return": trailing_6m,
                    "nav_at_purchase": nav,
                    "put_premium": 0.0, "call_premium": 0.0, "total_premium": 0.0,
                    "put_strike": None, "call_strike": None,
                    "expiry_date": pd.NaT, "spy_at_expiry": np.nan,
                    "put_payoff": np.nan, "call_payoff": np.nan,
                    "total_payoff": np.nan, "net_pnl": np.nan,
                }
                if hedge is not None:
                    nav -= hedge["total_premium"]
                    entry.update(
                        put_premium=hedge["put_premium"],
                        call_premium=hedge["call_premium"],
                        total_premium=hedge["total_premium"],
                        put_strike=hedge["put_strike"],
                        call_strike=hedge["call_strike"])
                    active_hedge = {
                        "units": hedge["notional_covered"] / spy_price,
                        "put_strike": hedge["put_strike"],
                        "call_strike": hedge["call_strike"],
                        "log_entry": entry,
                    }
                hedge_log.append(entry)

        # 3) Vol sleeve: monthly short strangle, two-event accounting. Settle the
        #    position sold at the previous roll, then (VIX < 25, and not the final
        #    roll) sell a new one. Premium is received at sell, intrinsic paid at
        #    settle; the month's vol_net_pnl is tracked separately for attribution
        #    and folded into the combined NAV through these cash flows. The VIX
        #    filter is checked ONLY here at the roll date -- a position opened in a
        #    calm month still bears the next month's crash. Inert when sleeve off.
        if vol_on and day in vol_roll_set:
            spy_roll = float(spy.loc[day])
            if active_strangle is not None:
                settle = volsleeve.settle_strangle(active_strangle, spy_roll)
                nav -= settle["total_intrinsic_paid"]
                vol_cash_today -= settle["total_intrinsic_paid"]
                total_vol_intrinsic += settle["total_intrinsic_paid"]
                vol_net_pnl_today = settle["vol_net_pnl"]
                vol_pnl_records.append({
                    "settle_date": day,
                    "vol_net_pnl": settle["vol_net_pnl"],
                    "premium_kept": settle["premium_kept"],
                    "intrinsic_paid": settle["total_intrinsic_paid"],
                })
                active_strangle = None
            if day != final_vol_roll:
                vix_roll = float(vix.loc[day])
                if volsleeve.should_sell(vix_roll):
                    pos = volsleeve.open_strangle(
                        spy_roll, vix_roll, float(rf_series.loc[day]), nav)
                    nav += pos["total_premium"]
                    vol_cash_today += pos["total_premium"]
                    total_vol_premium += pos["total_premium"]
                    active_strangle = pos
                    vol_months_active += 1
                else:
                    vol_months_flat += 1  # VIX >= 25: stay flat this month.

        record = {
            "date": day,
            "nav_factor_portfolio": nav,
            "nav_spy": spy_nav,
            "turnover": turnover,
            "transaction_cost": cost,
            "n_holdings": n_holdings,
        }
        if shorted:
            # Long book is fully invested (100% of equity); short book is
            # short_gross x equity. Net/gross expressed as fractions of the
            # open-equity base, so they read as 1 +/- short_gross by construction.
            record.update({
                "short_notional": short_notional_today,
                "short_book_return": short_ret,
                "short_pnl": short_pnl,
                "borrow_cost": borrow_today,
                "short_rebate": rebate_today,
                "net_carry": net_carry_today,
                "n_short_holdings": len(current_short_holdings),
                "short_turnover": short_turnover,
                "short_transaction_cost": short_cost,
                "gross_exposure_pct": (equity_base + short_notional_today) / equity_base,
                "net_exposure_pct": (equity_base - short_notional_today) / equity_base,
            })
        if vol_on:
            record.update({
                "vol_cash": vol_cash_today,          # net NAV impact from sleeve today
                "vol_net_pnl": vol_net_pnl_today,    # month P&L, NaN except settle days
                "vol_active": active_strangle is not None,
            })
        records.append(record)

    result = pd.DataFrame(records).set_index("date")

    # Average quarterly turnover excludes the initial day-one buy (turnover=1.0).
    quarterly_turnovers = [t for d, t in turnovers if d != rebalance_dates[0]]
    result.attrs["avg_quarterly_turnover"] = (
        float(np.mean(quarterly_turnovers)) if quarterly_turnovers else float("nan"))
    result.attrs["total_transaction_costs"] = total_costs
    result.attrs["rebalance_dates"] = rebalance_dates
    result.attrs["hedge_variant"] = hedge_variant
    result.attrs["short_gross"] = short_gross
    if shorted:
        short_qts = [t for d, t in short_turnovers if d != rebalance_dates[0]]
        result.attrs["avg_short_quarterly_turnover"] = (
            float(np.mean(short_qts)) if short_qts else float("nan"))
        result.attrs["total_borrow_cost"] = total_borrow
        result.attrs["total_short_rebate"] = total_rebate
        result.attrs["total_net_carry"] = total_rebate - total_borrow
        result.attrs["total_short_transaction_costs"] = total_short_costs
        result.attrs["short_holdings_by_date"] = short_holdings_by_date
        result.attrs["avg_net_exposure"] = float(result["net_exposure_pct"].mean())
        result.attrs["avg_gross_exposure"] = float(
            result["gross_exposure_pct"].mean())
    result.attrs["vol_overlay"] = vol_on
    if vol_on:
        vol_log = (pd.DataFrame(vol_pnl_records).set_index("settle_date")
                   if vol_pnl_records else pd.DataFrame())
        result.attrs["vol_pnl_log"] = vol_log
        result.attrs["total_vol_premium"] = total_vol_premium
        result.attrs["total_vol_intrinsic"] = total_vol_intrinsic
        result.attrs["vol_cumulative_pnl"] = total_vol_premium - total_vol_intrinsic
        result.attrs["vol_months_active"] = vol_months_active
        result.attrs["vol_months_flat"] = vol_months_flat
    _attach_hedge_summary(result, hedge_log, start_ts, end_ts)
    return result


def _trailing_return(series: pd.Series, date: pd.Timestamp,
                     lookback: int) -> float:
    """Trailing return of ``series`` over ``lookback`` sessions ending at ``date``.

    Returns NaN if there is not enough history before ``date``. The backtest
    pulls 15 months of pre-start prices, so at the first rebalance there is
    ample lookback for the 6-month (126-session) momentum rule.
    """
    pos = series.index.get_loc(date)
    if pos < lookback:
        return float("nan")
    return float(series.iloc[pos] / series.iloc[pos - lookback] - 1.0)


def _attach_hedge_summary(result: pd.DataFrame, hedge_log: list[dict],
                          start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> None:
    """Attach the per-quarter hedge log and aggregate hedge stats to ``.attrs``."""
    log_df = pd.DataFrame(hedge_log)
    result.attrs["hedge_log"] = log_df
    if log_df.empty:
        result.attrs["total_hedge_cost"] = 0.0
        result.attrs["total_hedge_payoff"] = 0.0
        result.attrs["n_quarters_active"] = 0
        result.attrs["n_quarters_with_payoff"] = 0
        result.attrs["avg_premium_drag_per_year"] = 0.0
        return

    active = log_df[log_df["hedge_active"]]
    total_cost = float(active["total_premium"].sum())
    total_payoff = float(active["total_payoff"].sum(skipna=True))
    n_payoff = int((active["total_payoff"].fillna(0) > 0).sum())

    # Premium drag per year: each quarter's premium as a fraction of the NAV it
    # was bought against, summed and divided by the number of years. This is the
    # average annual cost of carrying the hedge, independent of NAV level.
    premium_frac = (active["total_premium"] / active["nav_at_purchase"]).sum()
    years = (end_ts - start_ts).days / 365.25
    drag = float(premium_frac / years) if years > 0 else float("nan")

    result.attrs["total_hedge_cost"] = total_cost
    result.attrs["total_hedge_payoff"] = total_payoff
    result.attrs["n_quarters_active"] = int(len(active))
    result.attrs["n_quarters_with_payoff"] = n_payoff
    result.attrs["avg_premium_drag_per_year"] = drag
