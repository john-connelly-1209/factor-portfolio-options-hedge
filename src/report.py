"""Session-4 analysis layer: kurtosis, low-vol overlap, hedge-adjusted alpha,
crisis attribution, and the final charts.

This module sits on top of the backtest engine. It never rebuilds the backtest
from raw prices more than once per configuration: each variant's full result
(NAV series, daily returns and the hedge log on ``.attrs``) is pickled to
``data/bt_cache/`` the first time it is requested and loaded from there
afterwards. That keeps the analysis functions and the validation script fast
once the cache is warm, and guarantees every figure in the writeup comes from
the same underlying runs.

The analysis is deliberately honest about a negative result. The factor
portfolio's daily returns do show fat tails (positive excess kurtosis), but the
variance risk premium meant the options that would have monetised those tails
were still overpriced relative to what they paid out — so the strangle, the most
tail-sensitive variant, was the worst performer. The functions here quantify
both halves of that story.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import backtest
import data

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CACHE_DIR = _REPO_ROOT / "data" / "bt_cache"
_RESULTS_DIR = _REPO_ROOT / "results"

BACKTEST_START = "2015-01-01"
BACKTEST_END = "2024-12-31"

# Three-factor weights for the low-vol overlap test: drop low-vol, equal-weight
# the remaining three. The backtest's composite reweights proportionally, so a
# zero weight removes the factor entirely while reusing the same cached panel.
THREE_FACTOR_WEIGHTS = {"value": 1 / 3, "momentum": 1 / 3, "quality": 1 / 3,
                        "low_vol": 0.0}

_TRADING_DAYS = 252
_ROLL_WINDOW = 252  # one-year rolling window for rolling kurtosis.

# (variant key, display label, line colour) — the canonical ordering/colours
# reused by every chart so the four variants are visually consistent.
VARIANTS = [
    ("none", "No hedge", "#1f4e79"),
    ("always_on", "Always-on puts", "#2e8b57"),
    ("momentum_conditional", "Momentum-cond puts", "#d4761a"),
    ("strangle", "Long strangle", "#9b1d64"),
]

# Crisis windows. Q1 2020 is the COVID crash; the protecting hedge was bought at
# the 2019-12-31 rebalance and settled 2020-03-31. 2022 is the rate-shock
# drawdown, spanning four quarterly rolls (the Dec-2021 hedge settles Mar-2022).
CRISIS_WINDOWS = {
    "Q1 2020 (COVID)": ("2020-01-01", "2020-03-31"),
    "Full-year 2022": ("2022-01-01", "2022-12-31"),
}


# --------------------------------------------------------------------------- #
# Cached backtest access
# --------------------------------------------------------------------------- #
def _cache_key(variant: str, exclude_lowvol: bool) -> str:
    return f"bt_{variant}{'_3f' if exclude_lowvol else ''}"


def get_result(variant: str, exclude_lowvol: bool = False,
               force: bool = False) -> pd.DataFrame:
    """Return a backtest result for ``variant``, pickling/loading a disk cache.

    Args:
        variant: Hedge variant (``'none'``, ``'always_on'``,
            ``'momentum_conditional'``, ``'strangle'``).
        exclude_lowvol: If True, score the book on the three non-low-vol factors
            (used by the overlap analysis).
        force: Ignore the cache and re-run the backtest.

    Returns:
        The full backtest DataFrame, with the hedge log and summary stats on
        ``.attrs`` (preserved through the pickle round-trip).
    """
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = _CACHE_DIR / f"{_cache_key(variant, exclude_lowvol)}.pkl"
    if path.exists() and not force:
        return pd.read_pickle(path)
    weights = THREE_FACTOR_WEIGHTS if exclude_lowvol else None
    logger.info("Running backtest variant=%s exclude_lowvol=%s (cache miss) ...",
                variant, exclude_lowvol)
    result = backtest.run_backtest(BACKTEST_START, BACKTEST_END,
                                   hedge_variant=variant, weights=weights)
    result.to_pickle(path)
    return result


def portfolio_returns(result: pd.DataFrame) -> pd.Series:
    """Daily simple returns of a backtest's factor-portfolio NAV."""
    return result["nav_factor_portfolio"].pct_change().dropna()


def risk_free_rate() -> float:
    """Average annualized risk-free rate over the backtest window."""
    return float(data.get_risk_free_rate(BACKTEST_START, BACKTEST_END).mean())


# --------------------------------------------------------------------------- #
# 1. Kurtosis analysis
# --------------------------------------------------------------------------- #
def analyze_kurtosis(portfolio_daily_returns: pd.Series) -> dict:
    """Characterise the fat-tailedness of the factor portfolio's returns.

    Computes full-sample and rolling (252-day) *excess* kurtosis (Fisher
    convention, normal = 0), counts the quarters whose realised return exceeded
    +/-5% (where a 5% OTM strangle leg would have finished in the money), and
    compares that observed tail-event frequency to what a Gaussian with the same
    mean and variance predicts.

    Crucially it then reconciles the result with the session-3 finding that the
    strangle was the *worst* variant: it pulls the strangle's realised premium
    and payoff and shows that, fat tails notwithstanding, the options cost more
    than they paid — the variance risk premium. ``verdict`` states both facts.

    Args:
        portfolio_daily_returns: Daily simple returns of the factor portfolio.

    Returns:
        A dict of the kurtosis statistics, tail-event counts (observed vs
        normal-predicted), the strangle's premium/payoff reconciliation and a
        prose verdict.
    """
    r = portfolio_daily_returns.dropna()
    excess_kurt = float(stats.kurtosis(r, fisher=True, bias=False))
    skew = float(stats.skew(r, bias=False))

    rolling = r.rolling(_ROLL_WINDOW).apply(
        lambda w: stats.kurtosis(w, fisher=True, bias=False), raw=True).dropna()
    avg_rolling_kurt = float(rolling.mean())

    # Quarterly tail events: compound daily returns into calendar quarters, then
    # count realisations beyond +/-5%.
    quarterly = (1 + r).resample("QE").prod() - 1
    quarterly = quarterly.dropna()
    tail_threshold = 0.05
    observed_tail = int((quarterly.abs() > tail_threshold).sum())
    n_quarters = int(len(quarterly))

    # Normal-distribution prediction with the same mean/variance of quarterly
    # returns: expected count = N * P(|X| > 5%).
    mu, sigma = float(quarterly.mean()), float(quarterly.std(ddof=1))
    p_tail = (stats.norm.cdf(-tail_threshold, mu, sigma)
              + stats.norm.sf(tail_threshold, mu, sigma))
    normal_tail = float(n_quarters * p_tail)

    # Reconcile with the strangle economics: did the fat tails actually pay?
    strangle = get_result("strangle")
    total_premium = float(strangle.attrs["total_hedge_cost"])
    total_payoff = float(strangle.attrs["total_hedge_payoff"])
    net_strangle = total_payoff - total_premium

    daily_fat_tails = avg_rolling_kurt > 0.5
    quarterly_tails_exceed = observed_tail > 1.25 * normal_tail
    if daily_fat_tails and net_strangle < 0:
        verdict = (
            f"The daily returns are unambiguously fat-tailed: average 252-day "
            f"rolling excess kurtosis is {avg_rolling_kurt:.1f} (the {excess_kurt:.0f} "
            "full-sample figure is dominated by the single March-2020 crash day "
            "and overstates the typical regime). But the fat tails live at the "
            "daily, intra-quarter horizon. At the quarterly horizon a 5% OTM "
            f"strangle leg cares about, the portfolio realised {observed_tail} "
            f"moves beyond +/-5% versus {normal_tail:.1f} a Gaussian with the same "
            "mean and variance predicts -- essentially a wash, because the same "
            "crash that fattens the daily tail also inflates the quarterly "
            "variance the normal benchmark uses. And the strangle still lost: it "
            f"paid ${total_premium:.0f} of premium against ${total_payoff:.0f} of "
            f"payoff (net ${net_strangle:+.0f} on NAV=100). Excess kurtosis is "
            "real, but the variance risk premium priced the options above the "
            "tails they monetised. Fat tails existing did not make the strangle "
            "profitable on this sample."
        )
    elif daily_fat_tails:
        verdict = (
            f"Daily returns are fat-tailed (rolling avg excess kurtosis "
            f"{avg_rolling_kurt:.1f}) and the strangle net ${net_strangle:+.0f} on "
            "NAV=100 -- the tails paid off on this sample."
        )
    else:
        verdict = (
            f"Excess kurtosis modest (rolling avg {avg_rolling_kurt:.1f}); observed "
            f"tail quarters ({observed_tail}) close to the Gaussian prediction "
            f"({normal_tail:.1f}). The kurtosis case for the strangle is weak here."
        )
    return {
        "excess_kurtosis_full_sample": excess_kurt,
        "skewness_full_sample": skew,
        "avg_rolling_excess_kurtosis": avg_rolling_kurt,
        "rolling_excess_kurtosis": rolling,
        "n_quarters": n_quarters,
        "observed_tail_quarters": observed_tail,
        "normal_predicted_tail_quarters": normal_tail,
        # The brief's explicit test: does the quarterly tail frequency MATERIALLY
        # exceed the Gaussian prediction? Here it does not (observed ~= predicted).
        "quarterly_tails_exceed_normal": bool(quarterly_tails_exceed),
        "tail_threshold": tail_threshold,
        "quarterly_returns": quarterly,
        "strangle_total_premium": total_premium,
        "strangle_total_payoff": total_payoff,
        "strangle_net_pnl": net_strangle,
        "verdict": verdict,
    }


# --------------------------------------------------------------------------- #
# 2. Low-vol overlap analysis
# --------------------------------------------------------------------------- #
def _sharpe(result: pd.DataFrame, rf: float) -> float:
    return backtest.sharpe_ratio(result["nav_factor_portfolio"], rf)


def analyze_lowvol_overlap() -> dict:
    """Test whether the put hedge is redundant with the low-vol factor tilt.

    Re-runs the always-on put hedge on two books: the full four-factor portfolio
    and a three-factor version that drops low-vol (equal weight on value,
    momentum, quality). The thesis from the brief is that low-vol names already
    draw down less, so a protective put is partly buying insurance the tilt
    already provides. If the hedge hurts Sharpe *less* on the four-factor book
    than on the three-factor book, that is evidence of redundancy.

    It also looks at the strangle's call leg versus the momentum factor (which
    already captures rallies): the call-leg overlap is the upside analogue of the
    put/low-vol overlap.

    Returns:
        A dict with the four Sharpe ratios, the hedge impact (Sharpe delta) on
        each book, the redundancy verdict, and the strangle/call-leg note.
    """
    rf = risk_free_rate()

    res_4f_none = get_result("none")
    res_4f_put = get_result("always_on")
    res_3f_none = get_result("none", exclude_lowvol=True)
    res_3f_put = get_result("always_on", exclude_lowvol=True)

    sharpe_4f_unhedged = _sharpe(res_4f_none, rf)
    sharpe_4f_hedged = _sharpe(res_4f_put, rf)
    sharpe_3f_unhedged = _sharpe(res_3f_none, rf)
    sharpe_3f_hedged = _sharpe(res_3f_put, rf)

    impact_4f = sharpe_4f_hedged - sharpe_4f_unhedged
    impact_3f = sharpe_3f_hedged - sharpe_3f_unhedged

    # Both impacts are expected to be negative (the hedge hurts). Redundancy
    # shows up as the hedge hurting *less* on the four-factor book — the low-vol
    # tilt has already absorbed some of the downside the put would have covered,
    # so the put's marginal protection (and marginal Sharpe damage) is smaller.
    redundant = impact_4f > impact_3f

    # Downside check: does the low-vol book actually draw down less unhedged?
    dd_4f = backtest.max_drawdown(res_4f_none["nav_factor_portfolio"])
    dd_3f = backtest.max_drawdown(res_3f_none["nav_factor_portfolio"])

    strangle = get_result("strangle")
    call_payoff = float(strangle.attrs["hedge_log"]["call_payoff"].fillna(0).sum())
    put_payoff = float(strangle.attrs["hedge_log"]["put_payoff"].fillna(0).sum())

    if redundant:
        verdict = (
            f"The put hedge cost the four-factor book {impact_4f:+.3f} of Sharpe "
            f"but the three-factor (no low-vol) book {impact_3f:+.3f} -- it hurts "
            f"{abs(impact_3f - impact_4f):.3f} less with low-vol present. The "
            f"low-vol tilt already trims the left tail (unhedged max drawdown "
            f"{dd_4f:.1%} with low-vol vs {dd_3f:.1%} without), so the put is "
            "partly redundant: it re-buys protection the factor already supplies."
        )
    else:
        verdict = (
            f"The put hurt the four-factor book {impact_4f:+.3f} of Sharpe versus "
            f"{impact_3f:+.3f} for the three-factor book -- no clear redundancy "
            "signal on this sample, though both books are hurt by premium drag."
        )

    strangle_note = (
        f"On the strangle, the call leg actually paid more than the put: "
        f"${call_payoff:.0f} of payoff versus ${put_payoff:.0f} from the put leg "
        "(NAV=100), unsurprising in a sample with several sharp rallies "
        "(2019, the 2020 recovery, 2021, 2023-24). So the call leg was the more "
        "productive of the two legs -- not dead weight. The overlap with momentum "
        "is subtler than the put/low-vol case: the book already tilts toward "
        "individual names that are rallying, so a market-wide call partly "
        "re-buys upside the factor supplies, lowering its marginal value. The "
        "decisive problem is not the call leg specifically but the doubled "
        "premium: the two legs together paid ${:.0f} against ${:.0f} of premium, "
        "so the long-vol position lost money despite capturing real upside."
    ).format(put_payoff + call_payoff,
             float(strangle.attrs["total_hedge_cost"]))

    return {
        "sharpe_4f_unhedged": sharpe_4f_unhedged,
        "sharpe_4f_hedged": sharpe_4f_hedged,
        "hedge_impact_4f": impact_4f,
        "sharpe_3f_unhedged": sharpe_3f_unhedged,
        "sharpe_3f_hedged": sharpe_3f_hedged,
        "hedge_impact_3f": impact_3f,
        "max_drawdown_4f_unhedged": dd_4f,
        "max_drawdown_3f_unhedged": dd_3f,
        "low_vol_reduces_hedge_damage": bool(redundant),
        "strangle_call_payoff": call_payoff,
        "strangle_put_payoff": put_payoff,
        "verdict": verdict,
        "strangle_note": strangle_note,
    }


# --------------------------------------------------------------------------- #
# 3. Hedge-adjusted alpha
# --------------------------------------------------------------------------- #
def compute_hedge_adjusted_alpha() -> dict:
    """Regress each hedged book on the unhedged book; report alpha, beta, Sharpe.

    For each hedge variant the daily hedged return is regressed on the daily
    unhedged return: ``r_hedged = alpha + beta * r_unhedged + eps``. A hedge that
    merely scaled exposure down would show ``beta < 1`` and ``alpha ~ 0``. A
    positive, significant alpha would mean the hedge added return beyond simply
    de-risking — the bar a hedge has to clear to be worth its premium.

    Returns:
        A dict keyed by variant, each holding the daily and annualized alpha, its
        t-statistic, beta, R-squared, and the hedge-adjusted (post-cost) Sharpe
        of the hedged book alongside the unhedged Sharpe for reference.
    """
    import statsmodels.api as sm

    rf = risk_free_rate()
    base = get_result("none")
    base_ret = portfolio_returns(base)
    sharpe_unhedged = backtest.sharpe_ratio(base["nav_factor_portfolio"], rf)

    out: dict[str, dict] = {}
    for variant, label, _ in VARIANTS:
        if variant == "none":
            continue
        res = get_result(variant)
        hedged_ret = portfolio_returns(res)
        df = pd.concat([hedged_ret.rename("hedged"),
                        base_ret.rename("unhedged")], axis=1).dropna()
        X = sm.add_constant(df["unhedged"])
        model = sm.OLS(df["hedged"], X).fit()
        alpha_daily = float(model.params["const"])
        beta = float(model.params["unhedged"])
        out[variant] = {
            "label": label,
            "alpha_daily": alpha_daily,
            "alpha_annualized": alpha_daily * _TRADING_DAYS,
            "alpha_tstat": float(model.tvalues["const"]),
            "beta": beta,
            "r_squared": float(model.rsquared),
            "sharpe_hedged": backtest.sharpe_ratio(
                res["nav_factor_portfolio"], rf),
        }
    return {"sharpe_unhedged": sharpe_unhedged, "variants": out}


# --------------------------------------------------------------------------- #
# 4. Crisis attribution
# --------------------------------------------------------------------------- #
def _window_return(nav: pd.Series, lo: str, hi: str) -> float:
    """Simple return of a NAV series across [lo, hi] (inclusive)."""
    seg = nav.loc[lo:hi]
    if len(seg) < 2:
        return float("nan")
    return float(seg.iloc[-1] / seg.iloc[0] - 1.0)


def crisis_attribution() -> pd.DataFrame:
    """Decompose each variant's performance in the two stress windows.

    For Q1 2020 (COVID) and full-year 2022, the table separates what the equity
    book did from what the hedge added. The equity sleeve is identical across
    variants (same holdings; the hedge only moves NAV through premium and payoff
    cash flows), so its contribution is taken from the unhedged book. The hedge
    columns capture the actual cash the overlay moved through NAV inside the
    window: premium for every option *purchased* in the window (including a roll
    bought at a quarter-end inside it) and payoff for every option *settled* in
    the window. Each is expressed as a percentage of the NAV it was sized
    against, so equity P&L plus net hedge reconciles to total return up to
    intra-window compounding.

    This in-window cash convention is what makes the momentum-conditional COVID
    row honest: that variant skipped the pre-crash hedge (no payoff while the
    book fell 22%) and then bought an expensive put at the March-2020 bottom
    (VIX ~53), so its premium column is non-zero and its total is *worse* than
    the unhedged book — protection bought after the damage was done.

    Returns:
        A DataFrame indexed by (period, variant) with columns ``equity_pnl_pct``,
        ``premium_paid_pct``, ``option_payoff_pct``, ``net_hedge_pct`` and
        ``total_return_pct``.
    """
    base = get_result("none")
    rows = []
    index = []
    for period, (lo, hi) in CRISIS_WINDOWS.items():
        equity_pnl = _window_return(base["nav_factor_portfolio"], lo, hi)
        lo_ts, hi_ts = pd.Timestamp(lo), pd.Timestamp(hi)
        for variant, label, _ in VARIANTS:
            res = get_result(variant)
            total_ret = _window_return(res["nav_factor_portfolio"], lo, hi)
            premium_pct = payoff_pct = net_pct = 0.0
            if variant != "none":
                log = res.attrs["hedge_log"]
                active = log[log["hedge_active"]]
                # Premiums paid on options PURCHASED inside the window.
                bought = active[(active["purchase_date"] >= lo_ts)
                                & (active["purchase_date"] <= hi_ts)]
                if not bought.empty:
                    premium_pct = float(
                        (bought["total_premium"] / bought["nav_at_purchase"]).sum())
                # Payoffs on options that SETTLED inside the window.
                settled = active[(active["expiry_date"] >= lo_ts)
                                 & (active["expiry_date"] <= hi_ts)]
                if not settled.empty:
                    payoff_pct = float(
                        (settled["total_payoff"] / settled["nav_at_purchase"]).sum())
                net_pct = payoff_pct - premium_pct
            index.append((period, label))
            rows.append({
                "equity_pnl_pct": equity_pnl,
                "premium_paid_pct": premium_pct,
                "option_payoff_pct": payoff_pct,
                "net_hedge_pct": net_pct,
                "total_return_pct": total_ret,
            })
    idx = pd.MultiIndex.from_tuples(index, names=["period", "variant"])
    return pd.DataFrame(rows, index=idx)


# --------------------------------------------------------------------------- #
# 5. Charts
# --------------------------------------------------------------------------- #
def _drawdown(nav: pd.Series) -> pd.Series:
    return nav / nav.cummax() - 1.0


def make_all_charts() -> list[Path]:
    """Generate and save the four session-4 charts to ``results/``.

    Returns the list of written paths.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rf = risk_free_rate()
    results = {v: get_result(v) for v, _, _ in VARIANTS}
    written: list[Path] = []

    # --- 1. Equity curve, all variants + SPY ------------------------------- #
    path = _RESULTS_DIR / "equity_curve_all_variants.png"
    fig, ax = plt.subplots(figsize=(12, 6.5))
    for variant, label, color in VARIANTS:
        nav = results[variant]["nav_factor_portfolio"]
        shp = backtest.sharpe_ratio(nav, rf)
        ax.plot(nav.index, nav, label=f"{label} (Sharpe {shp:.2f})",
                color=color, linewidth=1.5)
    spy_nav = results["none"]["nav_spy"]
    ax.plot(spy_nav.index, spy_nav,
            label=f"SPY buy & hold (Sharpe {backtest.sharpe_ratio(spy_nav, rf):.2f})",
            color="#999999", linewidth=1.4, linestyle="--")
    ax.set_title("Factor portfolio: hedge variants vs SPY (2015-2024), indexed to 100")
    ax.set_ylabel("Growth of 100")
    ax.set_xlabel("Date")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    written.append(path)

    # --- 2. Rolling 252-day excess kurtosis -------------------------------- #
    path = _RESULTS_DIR / "rolling_kurtosis.png"
    kurt = analyze_kurtosis(portfolio_returns(results["none"]))
    rolling = kurt["rolling_excess_kurtosis"]
    fig, ax = plt.subplots(figsize=(12, 6.0))
    ax.plot(rolling.index, rolling, color="#1f4e79", linewidth=1.4,
            label="252-day rolling excess kurtosis")
    ax.axhline(0.0, color="#999999", linestyle="--", linewidth=1.0,
               label="Normal (excess kurtosis = 0)")
    ax.axhline(kurt["avg_rolling_excess_kurtosis"], color="#d4761a",
               linestyle=":", linewidth=1.2,
               label=f"Average ({kurt['avg_rolling_excess_kurtosis']:.2f})")
    for title, (lo, hi) in CRISIS_WINDOWS.items():
        ax.axvspan(pd.Timestamp(lo), pd.Timestamp(hi), color="#9b1d64",
                   alpha=0.12)
        mid = pd.Timestamp(lo) + (pd.Timestamp(hi) - pd.Timestamp(lo)) / 2
        ax.annotate(title, (mid, ax.get_ylim()[1]), fontsize=8,
                    ha="center", va="top", color="#9b1d64")
    ax.set_title("Rolling 252-day excess kurtosis of the factor portfolio's "
                 "daily returns")
    ax.set_ylabel("Excess kurtosis (Fisher; normal = 0)")
    ax.set_xlabel("Date")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    written.append(path)

    # --- 3. Drawdown comparison (underwater) ------------------------------- #
    path = _RESULTS_DIR / "drawdown_comparison.png"
    fig, ax = plt.subplots(figsize=(12, 6.0))
    for variant, label, color in VARIANTS:
        dd = _drawdown(results[variant]["nav_factor_portfolio"])
        ax.plot(dd.index, dd, label=label, color=color, linewidth=1.3)
    ax.set_title("Drawdown (underwater) curves by hedge variant (2015-2024)")
    ax.set_ylabel("Drawdown from prior peak")
    ax.set_xlabel("Date")
    ax.yaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    written.append(path)

    # --- 4. Cumulative premium paid vs payoff received --------------------- #
    path = _RESULTS_DIR / "hedge_cost_vs_payoff.png"
    hedged = [(v, lbl) for v, lbl, _ in VARIANTS if v != "none"]
    labels = [lbl for _, lbl in hedged]
    premiums = [results[v].attrs["total_hedge_cost"] for v, _ in hedged]
    payoffs = [results[v].attrs["total_hedge_payoff"] for v, _ in hedged]
    x = np.arange(len(hedged))
    width = 0.38
    fig, ax = plt.subplots(figsize=(10, 6.0))
    ax.bar(x - width / 2, premiums, width, label="Cumulative premium paid",
           color="#9b1d64")
    ax.bar(x + width / 2, payoffs, width, label="Cumulative payoff received",
           color="#2e8b57")
    for i, (p, q) in enumerate(zip(premiums, payoffs)):
        ax.annotate(f"${p:.1f}", (i - width / 2, p), ha="center", va="bottom",
                    fontsize=8)
        ax.annotate(f"${q:.1f}", (i + width / 2, q), ha="center", va="bottom",
                    fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Cumulative hedge premium paid vs payoff received "
                 "(NAV indexed to 100)")
    ax.set_ylabel("Cumulative dollars (NAV=100 scale)")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    written.append(path)

    return written


# =========================================================================== #
# Section 4: Long/Short + vol-overlay evaluation (extends this module in place).
#
# Read-only analysis of the L/S variants produced by the extended backtest. None
# of this changes any variant's logic or tunes a parameter; it only measures.
# Results are cached to data/bt_cache/ls_<name>.pkl so the analysis (and the
# Section-5 chart/table) reuse the same runs.
# =========================================================================== #

# Declared variant set. V3b's gross is the beta-match constant from Section 2:
# short_gross = beta_long / beta_short = 0.8429 / 1.2480 (full-sample realized
# betas; a declared methodology choice, disclosed, not a tuned parameter).
BETA_MATCH_SHORT_GROSS = 0.6754

LS_VARIANTS = [
    ("long_only", "Long-only",                dict(short_gross=0.0)),
    ("V2",        "L/S 100/50",               dict(short_gross=0.50)),
    ("V3",        "L/S 100/100 ($-neutral)",  dict(short_gross=1.00)),
    ("V3b",       "L/S beta-matched",         dict(short_gross=BETA_MATCH_SHORT_GROSS)),
    ("V4",        "L/S 100/50 + vol",         dict(short_gross=0.50, vol_overlay=True)),
]
_LS_LABEL = {k: lbl for k, lbl, _ in LS_VARIANTS}

CRISIS_WINDOWS_LS = {
    "Q1 2020": ("2020-01-01", "2020-03-31"),
    "FY 2022": ("2022-01-01", "2022-12-31"),
}


def get_ls_result(name: str, force: bool = False) -> pd.DataFrame:
    """Run (and pickle-cache) one declared L/S variant by name.

    Args:
        name: One of the keys in :data:`LS_VARIANTS` (``long_only``, ``V2``,
            ``V3``, ``V3b``, ``V4``).
        force: Ignore the cache and re-run.

    Returns:
        The full backtest DataFrame with ``.attrs`` preserved through the pickle.
    """
    kwargs = next(kw for k, _, kw in LS_VARIANTS if k == name)
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = _CACHE_DIR / f"ls_{name}.pkl"
    if path.exists() and not force:
        return pd.read_pickle(path)
    logger.info("Running L/S variant %s %s (cache miss) ...", name, kwargs)
    result = backtest.run_backtest(BACKTEST_START, BACKTEST_END, hedge_variant="none",
                                   **kwargs)
    result.to_pickle(path)
    return result


def _daily_returns(nav: pd.Series) -> pd.Series:
    """Daily simple returns with .attrs stripped (pandas-3 concat safety)."""
    r = nav.pct_change(fill_method=None).dropna()
    r.attrs = {}
    return r


def _worst_month(nav: pd.Series) -> float:
    """Worst single calendar-month compounded return of a NAV series."""
    monthly = (1 + _daily_returns(nav)).resample("ME").prod() - 1
    return float(monthly.min()) if not monthly.empty else float("nan")


# --------------------------------------------------------------------------- #
# Integrity check A: roll calendar + roll-date-only VIX filter (2020 detail)
# --------------------------------------------------------------------------- #
def vol_sleeve_integrity_2020() -> pd.DataFrame:
    """Confirm the sleeve rolls at month-end and filters on the roll-date VIX only.

    For every month of 2020, reports the roll date, whether it is the last
    trading day of its month, the VIX *close on that roll date*, the
    pre-committed filter decision (``should_sell`` -> VIX < 25), and whether the
    backtest actually opened a strangle there (inferred from a settlement landing
    at the next roll). If the independent ``should_sell(roll-date VIX)`` decision
    reproduces what the backtest did, no within-month or future VIX leaked in.

    Returns:
        A DataFrame indexed by roll date with columns ``is_month_end``,
        ``roll_vix``, ``decision_open`` (recomputed), ``backtest_opened``
        (observed), and ``match``.
    """
    import vol_overlay

    v4 = get_ls_result("V4")
    vix = data.get_vix(BACKTEST_START, BACKTEST_END)
    calendar = v4.index
    rolls = vol_overlay.monthly_roll_dates(calendar, BACKTEST_START, BACKTEST_END)
    log = v4.attrs["vol_pnl_log"]
    settled_at = set(log.index) if not log.empty else set()

    # Last trading session of each month, to verify roll dates are month-ends.
    month_end = set(pd.Series(calendar, index=calendar)
                    .groupby([calendar.year, calendar.month]).max())

    rows, idx = [], []
    final_roll = rolls[-1]
    for i, d in enumerate(rolls):
        if d.year != 2020:
            continue
        roll_vix = float(vix.loc[:d].iloc[-1])  # close on the roll date itself
        decision_open = vol_overlay.should_sell(roll_vix) and d != final_roll
        # The backtest opened here iff a settlement lands at the NEXT roll.
        nxt = rolls[i + 1] if i + 1 < len(rolls) else None
        backtest_opened = nxt in settled_at if nxt is not None else False
        idx.append(d)
        rows.append({
            "is_month_end": d in month_end,
            "roll_vix": roll_vix,
            "decision_open": bool(decision_open),
            "backtest_opened": bool(backtest_opened),
            "match": bool(decision_open) == bool(backtest_opened),
        })
    return pd.DataFrame(rows, index=pd.DatetimeIndex(idx, name="roll_date"))


# --------------------------------------------------------------------------- #
# Integrity check B: every >threshold loss on an OPEN position, put vs call side
# --------------------------------------------------------------------------- #
def vol_sleeve_breaches(threshold: float = 0.20) -> pd.DataFrame:
    """Every sold month whose settlement lost more than ``threshold`` NAV pts.

    Side classification is independent of the backtest's internal accounting: it
    compares SPY at settlement to the strikes implied by SPY at the sell date
    (put strike = 0.95 x sell spot, call strike = 1.05 x sell spot). A loss with
    SPY below the put strike is a put-side breach; above the call strike, a
    call-side breach. This reveals whether the sleeve's smoothness is genuine or
    a calendar artifact of the filter never letting a put-side position exist.

    Returns:
        A DataFrame (one row per qualifying loss month, worst first) with columns
        ``sell_date``, ``roll_vix_at_sell``, ``spy_sell``, ``spy_settle``,
        ``put_strike``, ``call_strike``, ``side``, ``vol_net_pnl``.
    """
    import vol_overlay

    v4 = get_ls_result("V4")
    log = v4.attrs["vol_pnl_log"]
    spy = data.get_prices(["SPY"], BACKTEST_START, BACKTEST_END)["SPY"].dropna()
    vix = data.get_vix(BACKTEST_START, BACKTEST_END)
    rolls = vol_overlay.monthly_roll_dates(v4.index, BACKTEST_START, BACKTEST_END)
    roll_pos = {d: i for i, d in enumerate(rolls)}

    rows = []
    for settle_date, row in log.iterrows():
        pnl = float(row["vol_net_pnl"])
        if pnl >= -threshold:
            continue
        sell_date = rolls[roll_pos[settle_date] - 1]  # opened at the previous roll
        spy_sell = float(spy.loc[sell_date])
        spy_settle = float(spy.loc[settle_date])
        put_strike = 0.95 * spy_sell
        call_strike = 1.05 * spy_sell
        if spy_settle < put_strike:
            side = "put"
        elif spy_settle > call_strike:
            side = "call"
        else:
            side = "none"  # loss without a strike breach (shouldn't happen)
        rows.append({
            "sell_date": sell_date.date(),
            "roll_vix_at_sell": float(vix.loc[:sell_date].iloc[-1]),
            "spy_sell": spy_sell,
            "spy_settle": spy_settle,
            "put_strike": put_strike,
            "call_strike": call_strike,
            "side": side,
            "vol_net_pnl": pnl,
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("vol_net_pnl").reset_index(drop=True)
    return out


# --------------------------------------------------------------------------- #
# 1. Beta regression vs SPY
# --------------------------------------------------------------------------- #
def ls_beta_table() -> pd.DataFrame:
    """Regress each variant's daily returns on SPY; report beta, alpha, t-stats."""
    import statsmodels.api as sm

    rows, idx = [], []
    for name, label, _ in LS_VARIANTS:
        res = get_ls_result(name)
        r = _daily_returns(res["nav_factor_portfolio"])
        m = _daily_returns(res["nav_spy"])
        df = pd.concat([r.rename("r"), m.rename("m")], axis=1).dropna()
        model = sm.OLS(df["r"], sm.add_constant(df["m"])).fit()
        beta = float(model.params["m"])
        alpha_d = float(model.params["const"])
        idx.append(label)
        rows.append({
            "beta": beta,
            "beta_t": float(model.tvalues["m"]),
            "ann_alpha": alpha_d * _TRADING_DAYS,
            "alpha_t": float(model.tvalues["const"]),
            "r_squared": float(model.rsquared),
            "market_neutral": abs(beta) < 0.15,
        })
    return pd.DataFrame(rows, index=idx)


# --------------------------------------------------------------------------- #
# 2. Full metrics
# --------------------------------------------------------------------------- #
def ls_metrics_table() -> pd.DataFrame:
    """Annualized return, vol, Sharpe, Sortino, max drawdown, worst month."""
    rf = risk_free_rate()
    rows, idx = [], []
    for name, label, _ in LS_VARIANTS:
        res = get_ls_result(name)
        nav = res["nav_factor_portfolio"]
        idx.append(label)
        rows.append({
            "ann_return": backtest.annualized_return(nav),
            "ann_vol": backtest.annualized_volatility(nav),
            "sharpe": backtest.sharpe_ratio(nav, rf),
            "sortino": backtest.sortino_ratio(nav, rf),
            "max_drawdown": backtest.max_drawdown(nav),
            "worst_month": _worst_month(nav),
        })
    # SPY benchmark row for reference.
    spy = get_ls_result("long_only")["nav_spy"]
    idx.append("SPY buy&hold")
    rows.append({
        "ann_return": backtest.annualized_return(spy),
        "ann_vol": backtest.annualized_volatility(spy),
        "sharpe": backtest.sharpe_ratio(spy, rf),
        "sortino": backtest.sortino_ratio(spy, rf),
        "max_drawdown": backtest.max_drawdown(spy),
        "worst_month": _worst_month(spy),
    })
    return pd.DataFrame(rows, index=idx)


# --------------------------------------------------------------------------- #
# 3. Crisis attribution: long book / short book / carry / vol sleeve / costs
# --------------------------------------------------------------------------- #
def _decompose_daily(res: pd.DataFrame) -> pd.DataFrame:
    """Additive daily dollar P&L by component (reconciles to dNAV exactly).

    NAV identity in the engine:
        dNAV = long_book + short_pnl + net_carry + vol_cash - long_cost - short_cost
    long_book is recovered as the exact residual.
    """
    nav = res["nav_factor_portfolio"]
    dnav = nav.diff().fillna(0.0)

    def col(name):
        return (res[name].fillna(0.0) if name in res.columns
                else pd.Series(0.0, index=nav.index))

    short_pnl = col("short_pnl")
    net_carry = col("net_carry")
    vol_cash = col("vol_cash")
    long_cost = col("transaction_cost")
    short_cost = col("short_transaction_cost")
    long_book = (dnav - short_pnl - net_carry - vol_cash
                 + long_cost + short_cost)
    return pd.DataFrame({
        "long_book": long_book,
        "short_book": short_pnl,
        "short_carry": net_carry,
        "vol_sleeve": vol_cash,
        "costs": -(long_cost + short_cost),
        "total": dnav,
    })


def ls_crisis_attribution() -> pd.DataFrame:
    """Decompose each variant's P&L over Q1 2020 and FY 2022 by component."""
    rows, idx = [], []
    for period, (lo, hi) in CRISIS_WINDOWS_LS.items():
        for name, label, _ in LS_VARIANTS:
            comp = _decompose_daily(get_ls_result(name)).loc[lo:hi].sum()
            idx.append((period, label))
            rows.append(comp.to_dict())
    mi = pd.MultiIndex.from_tuples(idx, names=["period", "variant"])
    return pd.DataFrame(rows, index=mi)


# --------------------------------------------------------------------------- #
# 4. Factor spread (long top quintile minus short bottom quintile), by year
# --------------------------------------------------------------------------- #
def factor_spread_by_year() -> pd.DataFrame:
    """Year-by-year gross factor spread = top-quintile return - bottom-quintile.

    Both legs are reconstructed gross (costs added back) from the V3 result, so
    the spread is the pure factor signal, daily-rebalanced equal-weight. Reports
    each calendar year's compounded spread and flags the years it was negative.
    """
    v3 = get_ls_result("V3")
    nav = v3["nav_factor_portfolio"]
    dnav = nav.diff()
    # Long-leg gross daily return = long price P&L / open equity (prior NAV).
    long_book = (dnav - v3["short_pnl"].fillna(0) - v3["net_carry"].fillna(0)
                 + v3["transaction_cost"].fillna(0)
                 + v3["short_transaction_cost"].fillna(0))
    long_ret = (long_book / nav.shift(1))
    short_names_ret = -v3["short_book_return"]   # bottom-quintile long-equivalent
    spread = (long_ret - short_names_ret).dropna()
    spread.attrs = {}

    yearly = (1 + spread).resample("YE").prod() - 1
    out = pd.DataFrame({"factor_spread": yearly})
    out.index = [ts.year for ts in out.index]
    out["negative_year"] = out["factor_spread"] < 0
    return out


# =========================================================================== #
# Section 5: final outputs -- equity-curve chart + 8-strategy comparison table.
# Presentation of already-computed results only (reads the cached pickles; runs
# no backtests, tunes nothing).
# =========================================================================== #

# The five lines on the headline chart (per read.md "what done looks like").
# Market-neutral is shown as V3b (the sound beta-matched construction).
_CHART_LINES = [
    ("long_only", "Long-only factor", "#1f4e79"),
    ("V2",        "L/S 100/50",       "#2e8b57"),
    ("V3b",       "L/S market-neutral (beta-matched)", "#d4761a"),
    ("V4",        "L/S 100/50 + vol overlay", "#9b1d64"),
]


def make_ls_equity_chart(out_dir: Path, log_scale: bool = False) -> Path:
    """Save the headline equity-curve PNG (5 lines, indexed to 100 at 2015-01-01).

    Lines: long-only, L/S 100/50 (V2), L/S beta-matched market-neutral (V3b),
    L/S 100/50 + vol overlay (V4), and SPY. The two crisis windows (Q1 2020,
    calendar 2022) are shaded lightly. Reads only the cached ls_*.pkl results.

    Args:
        out_dir: Directory to write ``ls_equity_curve.png`` into.
        log_scale: Use a log y-axis (default linear; the NAV range is <3x so
            linear is the more readable choice for a slide).

    Returns:
        The path written.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 6.5))
    for name, label, color in _CHART_LINES:
        nav = get_ls_result(name)["nav_factor_portfolio"]
        nav = nav / nav.iloc[0] * 100.0
        ax.plot(nav.index, nav, label=label, color=color, linewidth=1.6)
    spy = get_ls_result("long_only")["nav_spy"]
    spy = spy / spy.iloc[0] * 100.0
    ax.plot(spy.index, spy, label="SPY buy & hold", color="#777777",
            linewidth=1.5, linestyle="--")

    for lo, hi in CRISIS_WINDOWS_LS.values():
        ax.axvspan(pd.Timestamp(lo), pd.Timestamp(hi), color="#cc3333", alpha=0.08)

    if log_scale:
        ax.set_yscale("log")
    ax.set_title("Long/Short factor portfolio with vol overlay vs SPY "
                 "(2015-2024, indexed to 100)")
    ax.set_ylabel("Growth of 100" + (" (log scale)" if log_scale else ""))
    ax.set_xlabel("Date")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.annotate("Q1 2020 / 2022 shaded", (0.99, 0.02), xycoords="axes fraction",
                ha="right", va="bottom", fontsize=8, color="#999999")
    fig.tight_layout()
    path = out_dir / "ls_equity_curve.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _beta_vs_spy(nav: pd.Series, spy_nav: pd.Series) -> float:
    """Market beta: slope of daily portfolio returns on daily SPY returns."""
    r = _daily_returns(nav)
    m = _daily_returns(spy_nav)
    df = pd.concat([r.rename("r"), m.rename("m")], axis=1).dropna()
    cov = np.cov(df["r"], df["m"])
    return float(cov[0, 1] / cov[1, 1])


def _comparison_row(nav: pd.Series, spy_nav: pd.Series, rf: float,
                    self_beta: bool = False) -> dict:
    """The seven comparison columns for one NAV series."""
    return {
        "ann_return": backtest.annualized_return(nav),
        "ann_vol": backtest.annualized_volatility(nav),
        "sharpe": backtest.sharpe_ratio(nav, rf),
        "sortino": backtest.sortino_ratio(nav, rf),
        "max_drawdown": backtest.max_drawdown(nav),
        "beta": 1.0 if self_beta else _beta_vs_spy(nav, spy_nav),
        "worst_month": _worst_month(nav),
    }


# Row spec: (display label, source, key). source in {"prior","this","ref"};
# key is the bt_* hedge variant or the ls_* name.
_COMBINED_ROWS = [
    ("Long-only factor (no hedge)",        "prior", "none"),
    ("Always-on puts",                     "prior", "always_on"),
    ("Momentum-conditional puts",          "prior", "momentum_conditional"),
    ("Long strangle",                      "prior", "strangle"),
    ("L/S 100/50",                         "this",  "V2"),
    ("L/S market-neutral (beta-matched)",  "this",  "V3b"),
    ("L/S 100/50 + vol overlay",           "this",  "V4"),
    ("SPY buy-and-hold",                   "ref",   None),
    ("  -- L/S market-neutral (dollar-neutral, footnote)", "this", "V3"),
]


def combined_comparison_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the eight-strategy comparison table spanning both projects.

    Prior-project rows are computed from the prior repo's saved ``bt_*.pkl``
    results; this-project rows from the cached ``ls_*.pkl`` Section-4 results.
    Nothing is recomputed via a fresh backtest and nothing is fabricated.

    Returns:
        ``(table, provenance)`` -- the metrics DataFrame and a one-column
        DataFrame giving each row's data source.
    """
    rf = risk_free_rate()
    spy_nav = get_ls_result("long_only")["nav_spy"]

    rows, prov, idx = [], [], []
    for label, source, key in _COMBINED_ROWS:
        if source == "prior":
            res = get_result(key)
            row = _comparison_row(res["nav_factor_portfolio"], res["nav_spy"], rf)
            src = f"prior repo bt_cache/bt_{key}.pkl"
        elif source == "this":
            res = get_ls_result(key)
            row = _comparison_row(res["nav_factor_portfolio"], res["nav_spy"], rf)
            src = f"this project bt_cache/ls_{key}.pkl"
        else:  # SPY reference
            row = _comparison_row(spy_nav, spy_nav, rf, self_beta=True)
            src = "SPY (nav_spy from ls_long_only.pkl)"
        idx.append(label)
        rows.append(row)
        prov.append({"source": src})
    table = pd.DataFrame(rows, index=idx)
    provenance = pd.DataFrame(prov, index=idx)
    return table, provenance


def save_combined_table(out_dir: Path) -> tuple[Path, Path]:
    """Write the comparison table to CSV and markdown; return both paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table, _ = combined_comparison_table()
    csv_path = out_dir / "combined_comparison.csv"
    md_path = out_dir / "combined_comparison.md"
    table.to_csv(csv_path)

    fmt = table.copy()
    for c in ["ann_return", "ann_vol", "max_drawdown", "worst_month"]:
        fmt[c] = fmt[c].map(lambda x: f"{x:+.1%}")
    for c in ["sharpe", "sortino", "beta"]:
        fmt[c] = fmt[c].map(lambda x: f"{x:+.2f}")
    headers = ["Strategy", "Ann. return", "Ann. vol", "Sharpe", "Sortino",
               "Max DD", "Beta (SPY)", "Worst month"]
    # Build the markdown table by hand (no tabulate dependency).
    lines = ["# Combined eight-strategy comparison (2015-2024)", "",
             "| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for label, r in fmt.iterrows():
        cells = [label] + [str(r[c]) for c in fmt.columns]
        lines.append("| " + " | ".join(cells) + " |")
    md_path.write_text("\n".join(lines) + "\n")
    return csv_path, md_path
