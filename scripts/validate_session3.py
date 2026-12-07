"""Session 3 validation: Black-Scholes, hedge engine, four hedged backtests.

Runs five checks end-to-end:

1. Black-Scholes sanity: price a 5% OTM SPY put/call, check the range and
   put-call parity.
2. Hedge-engine logic: ``compute_hedge`` for each variant, including the
   momentum-conditional activate/skip rule.
3. All four backtests: comparison table (return, vol, Sharpe, Sortino, max
   drawdown, premium drag, hedge cost/payoff) plus active/payoff quarter counts.
4. Crisis-period hedge detail for Q1 2020 (COVID) and Q3-Q4 2022.
5. Equity-curve chart of all four variants + SPY saved to
   results/equity_curve_all_variants.png.

Run from the repo root:  python scripts/validate_session3.py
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
import options  # noqa: E402

BACKTEST_START = "2015-01-01"
BACKTEST_END = "2024-12-31"
RESULTS_DIR = _REPO_ROOT / "results"

# (variant key, display label, line color) for the four hedged/unhedged runs.
VARIANTS = [
    ("none", "No hedge", "#1f4e79"),
    ("always_on", "Always-on puts", "#2e8b57"),
    ("momentum_conditional", "Momentum-cond puts", "#d4761a"),
    ("strangle", "Long strangle", "#9b1d64"),
]


def _header(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# --------------------------------------------------------------------------- #
# Check 1 — Black-Scholes sanity
# --------------------------------------------------------------------------- #
def check_black_scholes() -> None:
    _header("CHECK 1 — Black-Scholes sanity (SPY=450, VIX=20, r=5%, T=0.25)")
    S, vix, r = 450.0, 20.0, 0.05
    put = options.price_put(S, vix, r)
    call = options.price_call(S, vix, r)
    print(f"Implied vol input (VIX/100 x 1.10):  {put['implied_vol']:.4f}")
    print(f"5% OTM put:  strike={put['strike']:.1f}  premium=${put['premium']:.2f}"
          f"  ({put['premium']/S:.2%} of spot)")
    print(f"5% OTM call: strike={call['strike']:.1f}  premium=${call['premium']:.2f}"
          f"  ({call['premium']/S:.2%} of spot)")

    # Greeks sanity (put delta in (-1, 0), gamma > 0).
    delta = options.put_delta(S, put["strike"], 0.25, r, put["implied_vol"])
    gamma = options.put_gamma(S, put["strike"], 0.25, r, put["implied_vol"])
    print(f"Put delta={delta:+.3f} (expect -1..0), gamma={gamma:.5f} (expect >0)")

    # Put-call parity at a COMMON strike: C - P = S - K e^{-rT}. Use the put's
    # strike for both legs so parity is exact under one shared sigma.
    import math
    K = put["strike"]
    sigma = put["implied_vol"]
    c_atK = options.black_scholes_call(S, K, 0.25, r, sigma)
    p_atK = options.black_scholes_put(S, K, 0.25, r, sigma)
    lhs = c_atK - p_atK
    rhs = S - K * math.exp(-r * 0.25)
    print(f"Put-call parity at K={K:.1f}: C-P={lhs:.4f} vs S-Ke^(-rT)={rhs:.4f} "
          f"(diff={abs(lhs - rhs):.2e})")

    ok_range = 5.0 <= put["premium"] <= 15.0
    ok_parity = abs(lhs - rhs) < 1e-6
    print(f"\n[{'PASS' if ok_range else 'WARN'}] put premium "
          f"${put['premium']:.2f} {'in' if ok_range else 'outside'} $5-15 ballpark")
    print(f"[{'PASS' if ok_parity else 'FAIL'}] put-call parity holds")


# --------------------------------------------------------------------------- #
# Check 2 — Hedge engine logic
# --------------------------------------------------------------------------- #
def check_hedge_engine() -> None:
    _header("CHECK 2 — Hedge engine (SPY=450, VIX=20, r=5%, NAV=100, cov=50%)")
    S, vix, r, nav = 450.0, 20.0, 0.05, 100.0

    def show(label: str, h: dict | None) -> None:
        if h is None:
            print(f"  {label:<34} -> None (no hedge bought)")
            return
        legs = f"put@{h['put_strike']:.1f}"
        if h["call_strike"] is not None:
            legs += f" + call@{h['call_strike']:.1f}"
        print(f"  {label:<34} -> premium=${h['total_premium']:.3f} "
              f"({h['total_premium']/nav:.2%} of NAV), {legs}")

    print("none:")
    show("compute_hedge('none')",
         options.compute_hedge("none", S, vix, r, -0.10, nav))
    print("always_on:")
    show("compute_hedge('always_on')",
         options.compute_hedge("always_on", S, vix, r, 0.05, nav))
    print("momentum_conditional (trailing 6m = +5%, uptrend):")
    pos = options.compute_hedge("momentum_conditional", S, vix, r, 0.05, nav)
    show("  trailing>=0 -> skip", pos)
    print("momentum_conditional (trailing 6m = -8%, downtrend):")
    neg = options.compute_hedge("momentum_conditional", S, vix, r, -0.08, nav)
    show("  trailing<0 -> hedge", neg)
    print("strangle:")
    show("compute_hedge('strangle')",
         options.compute_hedge("strangle", S, vix, r, 0.05, nav))

    ok = (pos is None and neg is not None
          and options.compute_hedge("none", S, vix, r, -0.1, nav) is None)
    strangle = options.compute_hedge("strangle", S, vix, r, 0.05, nav)
    always = options.compute_hedge("always_on", S, vix, r, 0.05, nav)
    ok_double = strangle["total_premium"] > always["total_premium"]
    print(f"\n[{'PASS' if ok else 'FAIL'}] momentum rule activates/skips correctly")
    print(f"[{'PASS' if ok_double else 'FAIL'}] strangle premium "
          f"(${strangle['total_premium']:.3f}) > put-only "
          f"(${always['total_premium']:.3f})")


# --------------------------------------------------------------------------- #
# Check 3 — All four backtests
# --------------------------------------------------------------------------- #
def run_all_variants() -> dict[str, pd.DataFrame]:
    results: dict[str, pd.DataFrame] = {}
    for key, label, _ in VARIANTS:
        print(f"  running variant '{key}' ...")
        results[key] = backtest.run_backtest(BACKTEST_START, BACKTEST_END,
                                              hedge_variant=key)
    return results


def check_comparison_table(results: dict[str, pd.DataFrame],
                           rf: float) -> None:
    _header("CHECK 3 — Four-variant comparison " + BACKTEST_START + " to " + BACKTEST_END)
    cols = (f"{'Variant':<22}{'AnnRet':>8}{'AnnVol':>8}{'Sharpe':>8}"
            f"{'Sortino':>9}{'MaxDD':>9}{'Prem/yr':>9}{'HedgeCost':>11}"
            f"{'HedgePay':>10}")
    print(cols)
    print("-" * len(cols))

    def metric_row(label: str, nav: pd.Series, attrs: dict | None) -> None:
        ann = backtest.annualized_return(nav)
        vol = backtest.annualized_volatility(nav)
        shp = backtest.sharpe_ratio(nav, rf)
        srt = backtest.sortino_ratio(nav, rf)
        dd = backtest.max_drawdown(nav)
        if attrs and attrs.get("hedge_variant", "none") != "none":
            prem = f"{attrs['avg_premium_drag_per_year']:>8.2%}"
            cost = f"${attrs['total_hedge_cost']:>9.2f}"
            pay = f"${attrs['total_hedge_payoff']:>8.2f}"
        else:
            prem, cost, pay = f"{'-':>8}", f"{'-':>10}", f"{'-':>9}"
        print(f"{label:<22}{ann:>8.1%}{vol:>8.1%}{shp:>8.2f}{srt:>9.2f}"
              f"{dd:>9.1%}{prem}{cost}{pay}")

    for key, label, _ in VARIANTS:
        res = results[key]
        metric_row(label, res["nav_factor_portfolio"], res.attrs)
    # SPY benchmark (same across runs).
    metric_row("SPY buy-and-hold", results["none"]["nav_spy"], None)

    print("\nHedge activity (active quarters / quarters with payoff > 0):")
    for key, label, _ in VARIANTS:
        if key == "none":
            continue
        a = results[key].attrs
        print(f"  {label:<22} active={a['n_quarters_active']:>2}  "
              f"payoff>0={a['n_quarters_with_payoff']:>2}")
    print("\n[PASS] all four variants ran and produced metrics")


# --------------------------------------------------------------------------- #
# Check 4 — Crisis-period hedge detail
# --------------------------------------------------------------------------- #
def check_crisis_detail(results: dict[str, pd.DataFrame]) -> None:
    _header("CHECK 4 — Crisis-period hedge detail (premium / payoff / net)")

    def show_window(title: str, lo: str, hi: str) -> None:
        print(f"\n{title}:")
        print(f"  {'Variant':<22}{'Buy':>11}{'Expiry':>11}{'Premium':>10}"
              f"{'Payoff':>10}{'Net':>10}")
        for key, label, _ in VARIANTS:
            if key == "none":
                continue
            log = results[key].attrs["hedge_log"]
            if log.empty:
                continue
            window = log[(log["purchase_date"] >= lo)
                         & (log["purchase_date"] <= hi)]
            for _, row in window.iterrows():
                if not row["hedge_active"]:
                    print(f"  {label:<22}{row['purchase_date'].date()!s:>11}"
                          f"{'skipped':>11}{'-':>10}{'-':>10}{'-':>10}")
                    continue
                exp = (row["expiry_date"].date()
                       if pd.notna(row["expiry_date"]) else "open")
                payoff = row["total_payoff"]
                net = row["net_pnl"]
                print(f"  {label:<22}{row['purchase_date'].date()!s:>11}"
                      f"{exp!s:>11}{row['total_premium']:>10.3f}"
                      f"{payoff:>10.3f}{net:>+10.3f}")

    # The hedge protecting the COVID crash is the one bought at 2019-12-31 and
    # settled at 2020-03-31; the 2022 drawdown spans several quarterly rolls.
    show_window("Q1 2020 (COVID crash) — hedge bought Dec 2019, expires Mar 2020",
                "2019-12-01", "2020-01-15")
    show_window("Q3-Q4 2022 (drawdown) — hedges bought Jun-Sep 2022",
                "2022-06-01", "2022-10-15")

    # Drawdown reduction vs unhedged across each crisis window.
    print("\nMax drawdown within crisis windows (hedged vs unhedged):")
    for title, lo, hi in [("COVID (2020-02-01..2020-04-30)", "2020-02-01", "2020-04-30"),
                          ("2022 (2022-08-01..2022-12-31)", "2022-08-01", "2022-12-31")]:
        print(f"  {title}:")
        base = results["none"]["nav_factor_portfolio"].loc[lo:hi]
        base_dd = backtest.max_drawdown(base)
        for key, label, _ in VARIANTS:
            nav = results[key]["nav_factor_portfolio"].loc[lo:hi]
            dd = backtest.max_drawdown(nav)
            delta = dd - base_dd
            tag = "" if key == "none" else f"  (vs unhedged: {delta:+.2%})"
            print(f"    {label:<22} maxDD={dd:>7.2%}{tag}")


# --------------------------------------------------------------------------- #
# Check 5 — Equity-curve chart
# --------------------------------------------------------------------------- #
def check_equity_curve(results: dict[str, pd.DataFrame], rf: float) -> None:
    _header("CHECK 5 — Equity curve (all variants) -> results/...")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "equity_curve_all_variants.png"

    fig, ax = plt.subplots(figsize=(12, 6.5))
    for key, label, color in VARIANTS:
        nav = results[key]["nav_factor_portfolio"]
        shp = backtest.sharpe_ratio(nav, rf)
        ax.plot(nav.index, nav, label=f"{label} (Sharpe {shp:.2f})",
                color=color, linewidth=1.5)
    spy_nav = results["none"]["nav_spy"]
    spy_shp = backtest.sharpe_ratio(spy_nav, rf)
    ax.plot(spy_nav.index, spy_nav, label=f"SPY buy & hold (Sharpe {spy_shp:.2f})",
            color="#999999", linewidth=1.4, linestyle="--")

    ax.set_title("Factor portfolio: hedge variants vs SPY (2015-2024), indexed to 100")
    ax.set_ylabel("Growth of 100")
    ax.set_xlabel("Date")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"Saved equity curve to {out_path}")
    print("[PASS]" if out_path.exists() else "[FAIL]")


def main() -> None:
    check_black_scholes()
    check_hedge_engine()

    print("\nRunning all four backtest variants (uses cached prices/scores) ...")
    results = run_all_variants()
    rf = data.get_risk_free_rate(BACKTEST_START, BACKTEST_END).mean()
    print(f"Risk-free (avg ^IRX over period): {rf:.4%}")

    check_comparison_table(results, rf)
    check_crisis_detail(results)
    check_equity_curve(results, rf)
    _header("SESSION 3 VALIDATION COMPLETE")


if __name__ == "__main__":
    main()
