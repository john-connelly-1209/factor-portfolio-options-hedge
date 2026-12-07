"""Session 4 validation: kurtosis, low-vol overlap, hedge-adjusted alpha,
crisis attribution, final charts and the writeup.

Runs six checks end-to-end:

1. ``analyze_kurtosis`` — excess kurtosis (full-sample + rolling), observed vs
   normal-predicted tail-event quarters, and the verdict reconciling fat tails
   with the strangle's loss.
2. ``analyze_lowvol_overlap`` — always-on put hedge impact on the four-factor
   vs three-factor (no low-vol) book, and the redundancy verdict.
3. ``compute_hedge_adjusted_alpha`` — alpha/beta of each hedged book regressed
   on the unhedged book, plus hedge-adjusted Sharpe.
4. ``crisis_attribution`` — equity / premium / payoff / net decomposition for
   Q1 2020 and full-year 2022.
5. All four charts saved to results/.
6. results/performance_writeup.md exists and is > 2000 words.

Backtests are pulled from the pickle cache in data/bt_cache (warmed on first
run); set ``--force`` to rebuild them. Run from the repo root:

    python scripts/validate_session4.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

import report  # noqa: E402

RESULTS_DIR = _REPO_ROOT / "results"
WRITEUP = RESULTS_DIR / "performance_writeup.md"
CHARTS = [
    "equity_curve_all_variants.png",
    "rolling_kurtosis.png",
    "drawdown_comparison.png",
    "hedge_cost_vs_payoff.png",
]


def _header(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def check_kurtosis() -> bool:
    _header("CHECK 1 — Kurtosis analysis")
    base = report.get_result("none")
    k = report.analyze_kurtosis(report.portfolio_returns(base))
    print(f"Full-sample excess kurtosis (Fisher, normal=0): "
          f"{k['excess_kurtosis_full_sample']:.2f}")
    print(f"Full-sample skewness:                            "
          f"{k['skewness_full_sample']:.2f}")
    print(f"Average 252-day rolling excess kurtosis:         "
          f"{k['avg_rolling_excess_kurtosis']:.2f}")
    print(f"Quarters in sample:                              {k['n_quarters']}")
    print(f"Observed |quarterly return| > 5%:                "
          f"{k['observed_tail_quarters']}")
    print(f"Normal-distribution predicted tail quarters:     "
          f"{k['normal_predicted_tail_quarters']:.2f}")
    print(f"Strangle premium / payoff / net (NAV=100):       "
          f"${k['strangle_total_premium']:.1f} / "
          f"${k['strangle_total_payoff']:.1f} / "
          f"${k['strangle_net_pnl']:+.1f}")
    print(f"\nVerdict:\n  {k['verdict']}")
    ok = k["observed_tail_quarters"] >= 0 and k["n_quarters"] > 0
    print(f"\n[{'PASS' if ok else 'FAIL'}] kurtosis analysis produced metrics")
    return ok


def check_lowvol_overlap() -> bool:
    _header("CHECK 2 — Low-vol / hedge overlap")
    o = report.analyze_lowvol_overlap()
    print(f"{'Book':<28}{'Unhedged':>10}{'Hedged':>10}{'Impact':>10}")
    print("-" * 58)
    print(f"{'Four-factor (with low-vol)':<28}{o['sharpe_4f_unhedged']:>10.3f}"
          f"{o['sharpe_4f_hedged']:>10.3f}{o['hedge_impact_4f']:>+10.3f}")
    print(f"{'Three-factor (no low-vol)':<28}{o['sharpe_3f_unhedged']:>10.3f}"
          f"{o['sharpe_3f_hedged']:>10.3f}{o['hedge_impact_3f']:>+10.3f}")
    print(f"\nUnhedged max drawdown: 4-factor {o['max_drawdown_4f_unhedged']:.1%} "
          f"vs 3-factor {o['max_drawdown_3f_unhedged']:.1%}")
    print(f"\nVerdict:\n  {o['verdict']}")
    print(f"\nStrangle call-leg note:\n  {o['strangle_note']}")
    ok = "sharpe_4f_hedged" in o
    print(f"\n[{'PASS' if ok else 'FAIL'}] overlap comparison produced metrics")
    return ok


def check_hedge_adjusted_alpha() -> bool:
    _header("CHECK 3 — Hedge-adjusted alpha (hedged regressed on unhedged)")
    a = report.compute_hedge_adjusted_alpha()
    print(f"Unhedged Sharpe (reference): {a['sharpe_unhedged']:.3f}\n")
    print(f"{'Variant':<22}{'AlphaAnn':>10}{'t(alpha)':>10}{'Beta':>8}"
          f"{'R^2':>8}{'Sharpe':>9}")
    print("-" * 67)
    for variant, d in a["variants"].items():
        print(f"{d['label']:<22}{d['alpha_annualized']:>10.2%}"
              f"{d['alpha_tstat']:>10.2f}{d['beta']:>8.2f}"
              f"{d['r_squared']:>8.3f}{d['sharpe_hedged']:>9.3f}")
    ok = len(a["variants"]) == 3
    print(f"\n[{'PASS' if ok else 'FAIL'}] alpha/beta computed for 3 hedge variants")
    return ok


def check_crisis_attribution() -> bool:
    _header("CHECK 4 — Crisis attribution (% of NAV)")
    df = report.crisis_attribution()
    pct = (df * 100).round(2)
    pct.columns = ["EquityP&L%", "Premium%", "Payoff%", "NetHedge%", "TotalRet%"]
    with __import__("pandas").option_context("display.width", 120):
        print(pct.to_string())
    ok = not df.empty
    print(f"\n[{'PASS' if ok else 'FAIL'}] crisis attribution table built")
    return ok


def check_charts() -> bool:
    _header("CHECK 5 — Final charts -> results/")
    written = report.make_all_charts()
    for p in written:
        print(f"  wrote {p.name}")
    ok = all((RESULTS_DIR / name).exists() for name in CHARTS)
    for name in CHARTS:
        exists = (RESULTS_DIR / name).exists()
        print(f"  [{'PASS' if exists else 'FAIL'}] {name}")
    print(f"\n[{'PASS' if ok else 'FAIL'}] all four charts present")
    return ok


def check_writeup() -> bool:
    _header("CHECK 6 — Writeup exists and is non-trivial")
    if not WRITEUP.exists():
        print(f"[FAIL] {WRITEUP} missing")
        return False
    words = len(WRITEUP.read_text(encoding="utf-8").split())
    ok = words > 2000
    print(f"  {WRITEUP.name}: {words} words")
    print(f"[{'PASS' if ok else 'FAIL'}] writeup > 2000 words")
    return ok


def main() -> None:
    if "--force" in sys.argv:
        for variant, excl in [("none", False), ("always_on", False),
                              ("momentum_conditional", False), ("strangle", False),
                              ("none", True), ("always_on", True)]:
            report.get_result(variant, exclude_lowvol=excl, force=True)

    results = [
        check_kurtosis(),
        check_lowvol_overlap(),
        check_hedge_adjusted_alpha(),
        check_crisis_attribution(),
        check_charts(),
        check_writeup(),
    ]
    _header("SESSION 4 VALIDATION " + ("COMPLETE -- ALL PASS" if all(results)
                                       else "FINISHED -- SOME CHECKS FAILED"))
    print(f"{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
