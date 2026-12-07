"""Black-Scholes pricing engine and the quarterly hedge engine.

Two responsibilities live here:

1. **Black-Scholes from scratch.** Put and call premia, plus the put delta and
   gamma for sanity checking. No options-pricing library is used — the
   cumulative normal is built from ``math.erf`` — because demonstrating the
   pricing math is an explicit project requirement.

2. **The hedge engine** (:func:`compute_hedge`). Given the current variant and
   market state at a quarterly rebalance, it decides what (if anything) to buy:
   a 5% OTM put, a 5% OTM strangle (put + call), or nothing. Strikes use a 5%
   OTM offset; implied vol is ``VIX/100 × 1.10`` (the project's skew multiplier
   that corrects Black-Scholes' underpricing of OTM puts); tenor is 3 months;
   notional coverage defaults to 50% of portfolio NAV.

The backtest layers the output of :func:`compute_hedge` onto the daily equity
P&L: premium is subtracted from NAV at purchase, and intrinsic value is added
back at expiry three months later (see :mod:`backtest`).
"""

from __future__ import annotations

import math

# --------------------------------------------------------------------------- #
# Hedge construction parameters (project brief, "Options hedge" section).
# These are pre-committed — do NOT tune them to the sample.
# --------------------------------------------------------------------------- #
SKEW_MULTIPLIER = 1.10      # VIX × 1.10 approximates the OTM-put vol smile.
DEFAULT_OTM_PCT = 0.05      # 5% out-of-the-money strikes (both legs).
DEFAULT_TENOR_YEARS = 0.25  # 3 months to expiration.
DEFAULT_COVERAGE = 0.50     # Hedge 50% of portfolio notional.

_VARIANTS = ("always_on", "none", "momentum_conditional", "strangle")


# --------------------------------------------------------------------------- #
# Black-Scholes building blocks
# --------------------------------------------------------------------------- #
def _norm_cdf(x: float) -> float:
    """Standard-normal CDF N(x), built from the error function (no SciPy)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    """Standard-normal PDF n(x)."""
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _d1_d2(S: float, K: float, T: float, r: float, sigma: float
           ) -> tuple[float, float]:
    """The ``d1`` and ``d2`` terms shared by the Black-Scholes formulae."""
    sqrt_T = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    return d1, d2


def black_scholes_put(S: float, K: float, T: float, r: float,
                      sigma: float) -> float:
    """Black-Scholes price of a European put option.

    Args:
        S: Current spot price of the underlying (SPY).
        K: Strike price.
        T: Time to expiration in years.
        r: Continuously-compounded risk-free rate (annualized decimal).
        sigma: Implied volatility (annualized decimal).

    Returns:
        The put premium per share. Degenerate inputs (non-positive T or sigma)
        collapse to the option's intrinsic value ``max(K - S, 0)``.
    """
    if T <= 0 or sigma <= 0:
        return max(K - S, 0.0)
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    return K * math.exp(-r * T) * _norm_cdf(-d2) - S * _norm_cdf(-d1)


def black_scholes_call(S: float, K: float, T: float, r: float,
                       sigma: float) -> float:
    """Black-Scholes price of a European call option.

    Args:
        S: Current spot price of the underlying (SPY).
        K: Strike price.
        T: Time to expiration in years.
        r: Continuously-compounded risk-free rate (annualized decimal).
        sigma: Implied volatility (annualized decimal).

    Returns:
        The call premium per share. Degenerate inputs (non-positive T or sigma)
        collapse to the option's intrinsic value ``max(S - K, 0)``.
    """
    if T <= 0 or sigma <= 0:
        return max(S - K, 0.0)
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    return S * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d2)


def put_delta(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Delta of a European put: N(d1) - 1 (a negative number)."""
    if T <= 0 or sigma <= 0:
        return -1.0 if S < K else 0.0
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return _norm_cdf(d1) - 1.0


def put_gamma(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Gamma of a European put (identical to a call's): n(d1) / (S·sigma·√T)."""
    if T <= 0 or sigma <= 0:
        return 0.0
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return _norm_pdf(d1) / (S * sigma * math.sqrt(T))


# --------------------------------------------------------------------------- #
# Pricing wrappers: VIX -> implied vol, OTM offset -> strike
# --------------------------------------------------------------------------- #
def _implied_vol(vix: float) -> float:
    """Implied vol input for OTM options: VIX (in %) as a decimal × skew."""
    return (vix / 100.0) * SKEW_MULTIPLIER


def price_put(spy_price: float, vix: float, risk_free_rate: float,
              otm_pct: float = DEFAULT_OTM_PCT,
              tenor_years: float = DEFAULT_TENOR_YEARS) -> dict:
    """Price a single OTM SPY put using VIX as the (skew-adjusted) vol input.

    Args:
        spy_price: Current SPY spot price.
        vix: VIX level (in percent, e.g. 20.0 for 20%).
        risk_free_rate: Annualized risk-free rate (decimal).
        otm_pct: Out-of-the-money fraction; strike = spot × (1 - otm_pct).
        tenor_years: Time to expiration in years.

    Returns:
        ``{'premium', 'strike', 'implied_vol', 'tenor'}`` for one put.
    """
    strike = spy_price * (1.0 - otm_pct)
    sigma = _implied_vol(vix)
    premium = black_scholes_put(spy_price, strike, tenor_years,
                                risk_free_rate, sigma)
    return {"premium": premium, "strike": strike,
            "implied_vol": sigma, "tenor": tenor_years}


def price_call(spy_price: float, vix: float, risk_free_rate: float,
               otm_pct: float = DEFAULT_OTM_PCT,
               tenor_years: float = DEFAULT_TENOR_YEARS) -> dict:
    """Price a single OTM SPY call (same skew multiplier, for strangle symmetry).

    Args:
        spy_price: Current SPY spot price.
        vix: VIX level (in percent, e.g. 20.0 for 20%).
        risk_free_rate: Annualized risk-free rate (decimal).
        otm_pct: Out-of-the-money fraction; strike = spot × (1 + otm_pct).
        tenor_years: Time to expiration in years.

    Returns:
        ``{'premium', 'strike', 'implied_vol', 'tenor'}`` for one call.
    """
    strike = spy_price * (1.0 + otm_pct)
    sigma = _implied_vol(vix)
    premium = black_scholes_call(spy_price, strike, tenor_years,
                                 risk_free_rate, sigma)
    return {"premium": premium, "strike": strike,
            "implied_vol": sigma, "tenor": tenor_years}


def put_payoff_at_expiry(spy_price_at_expiry: float, strike: float) -> float:
    """Intrinsic value of a put at expiry: max(strike - spot, 0)."""
    return max(strike - spy_price_at_expiry, 0.0)


def call_payoff_at_expiry(spy_price_at_expiry: float, strike: float) -> float:
    """Intrinsic value of a call at expiry: max(spot - strike, 0)."""
    return max(spy_price_at_expiry - strike, 0.0)


# --------------------------------------------------------------------------- #
# Hedge engine
# --------------------------------------------------------------------------- #
def compute_hedge(variant: str, spy_price: float, vix: float,
                  risk_free_rate: float, trailing_6m_spy_return: float,
                  portfolio_nav: float, coverage: float = DEFAULT_COVERAGE,
                  otm_pct: float = DEFAULT_OTM_PCT,
                  tenor_years: float = DEFAULT_TENOR_YEARS) -> dict | None:
    """Decide and price the hedge to buy this quarter for a given variant.

    The premium of an option is per-share (per unit of SPY). To cover
    ``coverage`` of portfolio NAV we buy ``notional_covered / spy_price``
    contracts-worth of SPY exposure, so the dollar premium scales the per-share
    premium by ``notional_covered / spy_price``. Likewise the per-quarter payoff
    (computed in the backtest) scales the per-share intrinsic value by the same
    number of units.

    Args:
        variant: One of ``'always_on'``, ``'none'``,
            ``'momentum_conditional'``, ``'strangle'``.
        spy_price: SPY spot on the rebalance date (used to price and to size).
        vix: VIX level (percent) on the rebalance date.
        risk_free_rate: Annualized risk-free rate (decimal).
        trailing_6m_spy_return: Trailing 6-month SPY return (decimal); only the
            ``momentum_conditional`` variant uses it.
        portfolio_nav: Current portfolio NAV, the base for notional coverage.
        coverage: Fraction of NAV to hedge (0.50 = half).
        otm_pct: OTM fraction for strikes (default 5%).
        tenor_years: Option tenor in years (default 0.25).

    Returns:
        A hedge dict (see below) when a hedge is bought, or ``None`` when the
        variant buys nothing this quarter (``'none'``, or
        ``'momentum_conditional'`` in a non-negative-momentum quarter). The dict
        has keys ``variant``, ``put_premium``, ``call_premium``,
        ``total_premium``, ``put_strike``, ``call_strike``, ``notional_covered``
        and ``hedge_active``. Premia are dollar amounts already scaled to the
        covered notional.
    """
    if variant not in _VARIANTS:
        raise ValueError(f"unknown hedge variant {variant!r}; "
                         f"expected one of {_VARIANTS}")

    if variant == "none":
        return None
    if variant == "momentum_conditional" and trailing_6m_spy_return >= 0:
        # Pre-committed rule: skip the hedge unless trailing 6m SPY return < 0.
        return None

    notional = portfolio_nav * coverage
    # Number of SPY units the covered notional represents; per-share premia and
    # payoffs are multiplied by this to get dollar figures at the NAV scale.
    units = notional / spy_price

    put = price_put(spy_price, vix, risk_free_rate, otm_pct, tenor_years)
    put_premium = put["premium"] * units
    put_strike = put["strike"]

    call_premium = 0.0
    call_strike = None
    if variant == "strangle":
        call = price_call(spy_price, vix, risk_free_rate, otm_pct, tenor_years)
        call_premium = call["premium"] * units
        call_strike = call["strike"]

    return {
        "variant": variant,
        "put_premium": put_premium,
        "call_premium": call_premium,
        "total_premium": put_premium + call_premium,
        "put_strike": put_strike,
        "call_strike": call_strike,
        "notional_covered": notional,
        "hedge_active": True,
    }
