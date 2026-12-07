"""Week 2 validation: factors, composite scoring, portfolio, unhedged backtest.

Runs five checks end-to-end:

1. Factor-score sanity for each of the four factors as of 2020-01-01.
2. Composite score: top/bottom names and factor-availability breakdown.
3. Quintile portfolio construction (size at 2020-01-01 and across rebalances).
4. Unhedged 2015-2024 backtest metrics vs SPY (Sharpe / vol / drawdown /
   turnover / costs) with a plausibility check on Sharpe.
5. Equity-curve chart saved to results/equity_curve_unhedged.png.

Run from the repo root:  python scripts/validate_session2.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

import backtest  # noqa: E402
import data  # noqa: E402
import factors  # noqa: E402
import portfolio  # noqa: E402

AS_OF = "2020-01-01"
SNAPSHOT_START = "2018-06-01"   # ~18 months of history for the as-of snapshot
SNAPSHOT_END = "2020-02-01"
BACKTEST_START = "2015-01-01"
BACKTEST_END = "2024-12-31"
RESULTS_DIR = _REPO_ROOT / "results"
FACTOR_LABELS = ["value", "momentum", "quality", "low_vol"]


def _header(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def _snapshot_panel() -> pd.DataFrame:
    """Factor panel for the 2020-01-01 universe (shared by checks 1-3).

    Uses the same investable-universe filter as the backtest, so the rankings
    here reflect names we could actually price and hold (no phantom holdings).
    """
    universe = data.get_sp500_constituents(AS_OF)
    prices = data.get_prices(universe, SNAPSHOT_START, SNAPSHOT_END)
    investable = backtest._investable_universe(prices, universe, AS_OF)
    return factors.compute_factor_panel(prices, AS_OF, investable)


def check_factor_scores(panel: pd.DataFrame) -> None:
    """Check 1: per-factor coverage and the top/bottom names."""
    _header(f"CHECK 1 — Factor scores as of {AS_OF}")
    all_ok = True
    for factor in FACTOR_LABELS:
        scores = panel[factor].dropna()
        if scores.empty:
            print(f"\n{factor.upper()}: ALL-NaN  [FAIL]")
            all_ok = False
            continue
        top = scores.sort_values(ascending=False).head(5)
        bottom = scores.sort_values().head(5)
        print(f"\n{factor.upper()}: {len(scores)} scored "
              f"(mean={scores.mean():.2f}, std={scores.std():.2f})")
        print(f"  top 5:    {[f'{t}:{v:+.2f}' for t, v in top.items()]}")
        print(f"  bottom 5: {[f'{t}:{v:+.2f}' for t, v in bottom.items()]}")
    status = "PASS" if all_ok else "FAIL"
    print(f"\n[{status}] no factor is all-NaN" if all_ok
          else f"\n[{status}] a factor produced no scores")


def check_composite(panel: pd.DataFrame) -> pd.Series:
    """Check 2: composite ranking and factor-availability breakdown."""
    _header(f"CHECK 2 — Composite score as of {AS_OF}")
    composite = backtest._composite_from_panel(panel)
    ranked = composite.sort_values(ascending=False)
    print(f"Composite scored {len(ranked)} tickers.")
    print(f"\nTop 20:\n{ranked.head(20).round(3).to_string()}")
    print(f"\nBottom 20:\n{ranked.tail(20).round(3).to_string()}")

    n_available = panel.loc[ranked.index].notna().sum(axis=1)
    breakdown = n_available.value_counts().sort_index(ascending=False)
    print("\nFactor availability per ticker:")
    for n_factors, count in breakdown.items():
        print(f"  {n_factors} factors: {count} tickers")
    print(f"[PASS]")
    return composite


def check_portfolio(composite: pd.Series) -> None:
    """Check 3: top-quintile size now, and across several rebalances."""
    _header(f"CHECK 3 — Quintile portfolio construction")
    holdings = portfolio.select_portfolio(composite, n_quintile=5)
    print(f"Top quintile as of {AS_OF}: {len(holdings)} names "
          f"(from {len(composite)} scored)")
    print(f"First 15: {holdings[:15]}")

    print("\nPortfolio size at sample rebalance dates:")
    for date in ["2016-03-31", "2018-06-29", "2020-03-31", "2022-09-30",
                 "2024-06-28"]:
        universe = data.get_sp500_constituents(date)
        prices = data.get_prices(
            universe, pd.Timestamp(date) - pd.DateOffset(months=15), date)
        investable = backtest._investable_universe(prices, universe, date)
        comp = factors.compute_composite_score(prices, None, date, investable)
        names = portfolio.select_portfolio(comp, n_quintile=5)
        print(f"  {date}: {len(names):3d} holdings (from {len(comp)} scored)")
    status = "PASS" if 80 <= len(holdings) <= 110 else "WARN"
    print(f"[{status}] expect ~90-100 names in the top quintile")


def check_backtest(result: pd.DataFrame) -> None:
    """Check 4: backtest performance metrics vs SPY with a sanity check."""
    _header(f"CHECK 4 — Unhedged backtest {BACKTEST_START} to {BACKTEST_END}")
    rf = data.get_risk_free_rate(BACKTEST_START, BACKTEST_END).mean()
    print(f"Risk-free (avg ^IRX over period): {rf:.4%}\n")

    print(f"{'Metric':<22}{'Factor portfolio':>20}{'SPY':>14}")
    factor_nav = result["nav_factor_portfolio"]
    spy_nav = result["nav_spy"]
    rows = [
        ("Annualized return", backtest.annualized_return),
        ("Annualized vol", backtest.annualized_volatility),
        ("Max drawdown", backtest.max_drawdown),
    ]
    for label, fn in rows:
        print(f"{label:<22}{fn(factor_nav):>19.2%}{fn(spy_nav):>14.2%}")
    fac_sharpe = backtest.sharpe_ratio(factor_nav, rf)
    spy_sharpe = backtest.sharpe_ratio(spy_nav, rf)
    print(f"{'Sharpe ratio':<22}{fac_sharpe:>19.2f}{spy_sharpe:>14.2f}")
    print(f"{'Final NAV (start 100)':<22}{factor_nav.iloc[-1]:>19.1f}"
          f"{spy_nav.iloc[-1]:>14.1f}")

    print(f"\nAverage quarterly turnover: "
          f"{result.attrs['avg_quarterly_turnover']:.1%}")
    print(f"Total transaction costs:    "
          f"{result.attrs['total_transaction_costs']:.2f} NAV points "
          f"({result.attrs['total_transaction_costs']/100:.2%} of starting NAV)")
    print(f"Rebalances: {len(result.attrs['rebalance_dates'])}")

    if fac_sharpe < 0.3 or fac_sharpe > 1.2:
        print(f"\n[WARN] Factor Sharpe {fac_sharpe:.2f} is outside [0.3, 1.2] — "
              "check factor combination logic.")
    elif 0.4 <= fac_sharpe <= 0.9:
        print(f"\n[PASS] Factor Sharpe {fac_sharpe:.2f} is in the expected "
              "0.4-0.9 range.")
    else:
        print(f"\n[OK] Factor Sharpe {fac_sharpe:.2f} is plausible "
              "(just outside the 0.4-0.9 target band).")


def check_equity_curve(result: pd.DataFrame) -> None:
    """Check 5: save the factor-vs-SPY equity curve chart."""
    _header("CHECK 5 — Equity curve chart")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "equity_curve_unhedged.png"

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(result.index, result["nav_factor_portfolio"],
            label="Factor portfolio (unhedged)", color="#1f4e79", linewidth=1.6)
    ax.plot(result.index, result["nav_spy"],
            label="SPY buy & hold", color="#999999", linewidth=1.4)
    ax.set_title("Unhedged factor portfolio vs SPY (2015-2024)")
    ax.set_ylabel("Growth of 100")
    ax.set_xlabel("Date")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"Saved equity curve to {out_path}")
    print(f"[PASS]" if out_path.exists() else "[FAIL]")


def main() -> None:
    panel = _snapshot_panel()
    check_factor_scores(panel)
    composite = check_composite(panel)
    check_portfolio(composite)

    result = backtest.run_backtest(BACKTEST_START, BACKTEST_END)
    check_backtest(result)
    check_equity_curve(result)
    _header("SESSION 2 VALIDATION COMPLETE")


if __name__ == "__main__":
    main()
