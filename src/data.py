"""Data layer for the factor-portfolio project.

Fetches and caches the four raw inputs the backtest needs:

* Point-in-time S&P 500 constituents (reconstructed from Wikipedia).
* Daily adjusted-close equity prices (yfinance, batched, cached as a matrix).
* Company fundamentals (SimFin bulk download, with a yfinance fallback).
* VIX and the 3-month T-bill yield (yfinance).

Every fetch caches to ``data/`` as parquet on first pull and loads from cache
on subsequent calls, so a cold run hits the network once and warm runs are
instant. This is research code: clarity over cleverness.
"""

from __future__ import annotations

import io
import json
import logging
import os
import warnings
from datetime import datetime
from pathlib import Path
from typing import Iterable, Union

import pandas as pd
import requests

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# A date can be passed as a string, datetime, or pandas Timestamp throughout.
DateLike = Union[str, datetime, pd.Timestamp]

# Resolve paths relative to the repo root so callers can run from any cwd.
_REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = _REPO_ROOT / "data"
SIMFIN_DIR = DATA_DIR / "simfin"

_WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
_WIKI_HEADERS = {"User-Agent": "Mozilla/5.0 (factor-portfolio research project)"}

# yfinance batch size: large enough to be fast, small enough to avoid timeouts.
_PRICE_BATCH_SIZE = 75

# Tickers a prior fetch proved yfinance serves no data for (acquired/delisted
# names whose symbol is gone from Yahoo). Persisted so warm runs don't re-attempt
# and re-fail them on every call. Loaded lazily; see _load_unavailable_prices.
_UNAVAILABLE_PRICES_PATH = DATA_DIR / "unavailable_prices.json"
_unavailable_prices_cache: set[str] | None = None


def _load_unavailable_prices() -> set[str]:
    """Load (once per process) the set of known price-unavailable tickers."""
    global _unavailable_prices_cache
    if _unavailable_prices_cache is None:
        try:
            _unavailable_prices_cache = set(
                json.loads(_UNAVAILABLE_PRICES_PATH.read_text()))
        except (OSError, ValueError):
            _unavailable_prices_cache = set()
    return _unavailable_prices_cache


def _mark_unavailable_prices(tickers: Iterable[str]) -> None:
    """Record tickers as price-unavailable and persist the set to disk."""
    cache = _load_unavailable_prices()
    before = len(cache)
    cache.update(tickers)
    if len(cache) != before:
        _ensure_dirs()
        _UNAVAILABLE_PRICES_PATH.write_text(json.dumps(sorted(cache)))


def _ensure_dirs() -> None:
    """Create the cache directories if they do not already exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SIMFIN_DIR.mkdir(parents=True, exist_ok=True)


def normalize_ticker(ticker: str) -> str:
    """Convert a Wikipedia-style ticker to the yfinance convention.

    Wikipedia writes share classes with a dot (``BRK.B``, ``BF.B``); yfinance
    expects a dash (``BRK-B``, ``BF-B``).

    Args:
        ticker: A ticker symbol in any common format.

    Returns:
        The ticker normalized for yfinance (dots replaced with dashes).
    """
    return ticker.strip().upper().replace(".", "-")


# --------------------------------------------------------------------------- #
# S&P 500 constituents
# --------------------------------------------------------------------------- #
def _scrape_sp500_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scrape the current-membership and change-history tables from Wikipedia.

    Returns:
        A ``(current, changes)`` tuple of DataFrames. ``current`` has a
        ``Symbol`` column; ``changes`` is flattened to the columns
        ``effective_date``, ``added_ticker``, ``removed_ticker`` and ``reason``.
    """
    resp = requests.get(_WIKI_URL, headers=_WIKI_HEADERS, timeout=30)
    resp.raise_for_status()
    tables = pd.read_html(io.StringIO(resp.text))

    current = tables[0]

    # The changes table has a two-level column header, e.g. ('Added', 'Ticker').
    changes_raw = tables[1]
    changes_raw.columns = ["_".join(str(c) for c in col).strip()
                           for col in changes_raw.columns]
    rename = {}
    for col in changes_raw.columns:
        low = col.lower()
        if "effective" in low:
            rename[col] = "effective_date"
        elif "added" in low and "ticker" in low:
            rename[col] = "added_ticker"
        elif "removed" in low and "ticker" in low:
            rename[col] = "removed_ticker"
        elif "reason" in low:
            rename[col] = "reason"
    changes = changes_raw.rename(columns=rename)
    keep = ["effective_date", "added_ticker", "removed_ticker", "reason"]
    changes = changes[[c for c in keep if c in changes.columns]].copy()
    changes["effective_date"] = pd.to_datetime(
        changes["effective_date"], errors="coerce"
    )
    changes = changes.dropna(subset=["effective_date"]).reset_index(drop=True)
    return current, changes


def _load_constituent_tables(force_refresh: bool = False
                             ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the current-list and change-history tables, using parquet cache."""
    _ensure_dirs()
    current_path = DATA_DIR / "sp500_current.parquet"
    changes_path = DATA_DIR / "sp500_changes.parquet"

    if not force_refresh and current_path.exists() and changes_path.exists():
        return pd.read_parquet(current_path), pd.read_parquet(changes_path)

    logger.info("Scraping S&P 500 constituents from Wikipedia ...")
    current, changes = _scrape_sp500_tables()
    current.to_parquet(current_path)
    changes.to_parquet(changes_path)
    return current, changes


def get_sp500_constituents(date: DateLike,
                           force_refresh: bool = False) -> list[str]:
    """Reconstruct point-in-time S&P 500 membership for a given date.

    Starts from the current membership and walks the change history backward,
    undoing every change that took effect *after* the target date. Processing
    in reverse-chronological order correctly handles names that were both added
    and removed during the interval.

    Args:
        date: The as-of date for which to reconstruct membership.
        force_refresh: If True, re-scrape Wikipedia instead of using the cache.

    Returns:
        A sorted list of yfinance-normalized tickers in the index on ``date``.
    """
    target = pd.Timestamp(date)
    current, changes = _load_constituent_tables(force_refresh=force_refresh)

    members = {normalize_ticker(s) for s in current["Symbol"].dropna()}

    # Undo each post-target change, most recent first.
    future = changes[changes["effective_date"] > target]
    for _, row in future.sort_values("effective_date", ascending=False).iterrows():
        added = row.get("added_ticker")
        removed = row.get("removed_ticker")
        if isinstance(added, str) and added.strip():
            members.discard(normalize_ticker(added))   # it wasn't in yet
        if isinstance(removed, str) and removed.strip():
            members.add(normalize_ticker(removed))     # it was still in
    return sorted(members)


# --------------------------------------------------------------------------- #
# Equity prices
# --------------------------------------------------------------------------- #
def _download_close(tickers: list[str], start: DateLike,
                    end: DateLike) -> pd.DataFrame:
    """Download adjusted close for ``tickers`` in batches via yfinance."""
    import yfinance as yf  # imported lazily so the module loads without network

    frames: list[pd.DataFrame] = []
    for i in range(0, len(tickers), _PRICE_BATCH_SIZE):
        batch = tickers[i:i + _PRICE_BATCH_SIZE]
        logger.info("Downloading prices %d-%d of %d ...",
                    i + 1, min(i + _PRICE_BATCH_SIZE, len(tickers)), len(tickers))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = yf.download(batch, start=start, end=end, auto_adjust=True,
                              progress=False, threads=True, group_by="column")
        if raw is None or raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            close = raw.xs("Close", axis=1, level=0)
        else:  # single ticker fell through without the Price level
            close = raw[["Close"]].rename(columns={"Close": batch[0]})
        frames.append(close)

    if not frames:
        return pd.DataFrame()
    prices = pd.concat(frames, axis=1)
    prices = prices.loc[:, ~prices.columns.duplicated()]
    return prices.sort_index()


def get_prices(tickers: Iterable[str], start: DateLike, end: DateLike,
               force_refresh: bool = False) -> pd.DataFrame:
    """Return a daily adjusted-close price matrix (dates x tickers).

    Prices are cached as a single growing matrix in ``data/prices.parquet``.
    On each call, any requested tickers or date range not already covered by the
    cache are downloaded and merged in. Delisted or otherwise unavailable
    tickers are warned about, not fatal.

    Args:
        tickers: Iterable of ticker symbols (any common format).
        start: First date (inclusive).
        end: Last date (inclusive).
        force_refresh: If True, ignore the cache and re-download.

    Returns:
        A DataFrame indexed by date with one column per available ticker,
        restricted to the requested tickers and date range.
    """
    _ensure_dirs()
    cache_path = DATA_DIR / "prices.parquet"
    requested = sorted({normalize_ticker(t) for t in tickers})
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)

    cache = None
    if cache_path.exists() and not force_refresh:
        cache = pd.read_parquet(cache_path)

    if cache is None or cache.empty:
        candidates = requested
    else:
        missing = [t for t in requested if t not in cache.columns]
        range_short = (cache.index.min() > start_ts) or (cache.index.max() < end_ts)
        # If the cached window is too narrow, refetch everything requested so the
        # whole matrix shares one date range; otherwise just grab new names.
        candidates = requested if range_short else missing

    # Skip names a previous fetch proved yfinance has no data for, so warm runs
    # don't re-download (and re-fail) every acquired/delisted ticker each call.
    unavailable = set() if force_refresh else _load_unavailable_prices()
    to_fetch = [t for t in candidates if t not in unavailable]
    have_established_cache = cache is not None and not cache.empty

    if to_fetch:
        fetched = _download_close(to_fetch, start_ts, end_ts)
        got = set(fetched.columns) if not fetched.empty else set()
        # Tickers entirely absent from the result have no Yahoo data at all;
        # remember them. (All-NaN-in-range columns may have data elsewhere, so
        # they are warned about but not permanently marked.)
        dead = [t for t in to_fetch if t not in got]
        for t in dead:
            warnings.warn(f"No price data for {t} (delisted or unavailable)")
        # Persist genuinely-dead tickers so warm runs skip them. Guard against a
        # cold-start total failure (no network) by requiring either an already
        # established cache or at least one success this call as proof the fetch
        # path works — then absence really means "no Yahoo data".
        if dead and not force_refresh and (have_established_cache or got):
            _mark_unavailable_prices(dead)
        if not fetched.empty:
            cache = fetched if cache is None else fetched.combine_first(cache)
            cache = cache.sort_index()
            cache.to_parquet(cache_path)
        elif cache is None:
            return pd.DataFrame()

    available = [t for t in requested if t in cache.columns]
    return cache.loc[start_ts:end_ts, available]


# --------------------------------------------------------------------------- #
# Fundamentals (SimFin with yfinance fallback)
# --------------------------------------------------------------------------- #
_SIMFIN_CACHE: dict[str, pd.DataFrame] = {}
_SIMFIN_ATTEMPTED = False

# Tickers SimFin lists under a different symbol than yfinance/Wikipedia use.
# Keys are in normalized (yfinance) form — dots already turned to dashes — and
# values are the exact symbol SimFin stores. SimFin uses dashes for share
# classes too (e.g. BRK-A), so most names need no alias; these are exceptions.
#
# Only map a class when the per-share *price* class also matches, since the
# value factor multiplies price by SimFin's share count. GOOGL->GOOG is safe
# (both split-adjusted to total shares). BRK-B is deliberately NOT mapped to
# BRK-A: SimFin reports A-share counts (~3.3M) while our price series is the
# B share (~1/1500 the price), so the implied market cap would be ~1500x wrong.
# Berkshire therefore scores on price-only factors, like the financials.
YFINANCE_TO_SIMFIN = {
    "GOOGL": "GOOG",   # SimFin carries Alphabet only under the GOOG line.
}


def _load_simfin_bulk(force_refresh: bool = False) -> dict[str, pd.DataFrame]:
    """Bulk-download and cache SimFin US income/balance/cashflow statements.

    Reads the API key from the ``SIMFIN_API_KEY`` environment variable if set,
    otherwise tries the legacy anonymous ``"free"`` key. SimFin's anonymous free
    access was deprecated, so without a registered key the bulk download returns
    HTTP 401; in that case this logs a clear warning and returns an empty dict so
    callers fall back to yfinance. SimFin caches the CSVs under ``data/simfin/``;
    results are also memoized in-process (including the failed state, to avoid
    retry storms).

    A free SimFin API key can be obtained at https://app.simfin.com/login —
    set it via ``SIMFIN_API_KEY`` to enable historical fundamentals.

    Returns:
        A dict with keys ``income``, ``balance`` and ``cashflow`` mapping to the
        respective quarterly statement DataFrames (indexed by Ticker, Report
        Date), or an empty dict if the download could not be authenticated.
    """
    global _SIMFIN_CACHE, _SIMFIN_ATTEMPTED
    if _SIMFIN_ATTEMPTED and not force_refresh:
        return _SIMFIN_CACHE
    _SIMFIN_ATTEMPTED = True

    import simfin as sf

    _ensure_dirs()
    api_key = os.environ.get("SIMFIN_API_KEY", "free")
    sf.set_api_key(api_key)
    sf.set_data_dir(str(SIMFIN_DIR))

    logger.info("Loading SimFin bulk fundamentals (downloads on first run) ...")
    # Load each statement independently so that a failure on one (e.g. a 401 on
    # balance/cashflow when only income was downloaded with a key) still yields
    # the statements that did load, instead of dropping all fundamentals.
    loaders = {
        "income": sf.load_income,
        "balance": sf.load_balance,
        "cashflow": sf.load_cashflow,
    }
    _SIMFIN_CACHE = {}
    failed: list[str] = []
    for name, loader in loaders.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _SIMFIN_CACHE[name] = loader(variant="quarterly", market="us")
        except Exception as exc:  # noqa: BLE001 - keep partial coverage on failure
            failed.append(name)
            logger.warning("SimFin %s statement unavailable: %s", name, exc)

    if failed:
        key_hint = ("the legacy anonymous 'free' key (now deprecated)"
                    if api_key == "free" else "the provided SIMFIN_API_KEY")
        loaded = ", ".join(_SIMFIN_CACHE) or "none"
        warnings.warn(
            f"SimFin could not load {', '.join(failed)} using {key_hint} "
            f"(loaded: {loaded}). This is usually an unset/invalid API key: "
            "the bulk endpoint returns HTTP 401 without a valid key. Set the "
            "SIMFIN_API_KEY environment variable (key from "
            "https://app.simfin.com/), then delete data/simfin/*.csv to force a "
            "fresh download. Names absent from the loaded statements fall back "
            "to yfinance (recent history only)."
        )
    return _SIMFIN_CACHE


def _resolve_simfin_ticker(level_values: pd.Index, ticker: str) -> str | None:
    """Match a normalized ticker to SimFin's index.

    Tries, in order: the symbol as given, then its ``YFINANCE_TO_SIMFIN`` alias
    (e.g. ``GOOGL`` -> ``GOOG``). For each candidate it also accepts SimFin's
    ``_delisted`` suffix (e.g. ``XOG_delisted``), since a point-in-time universe
    still contains names that have since left the market. Returns the matching
    SimFin symbol, or ``None`` if nothing matches.
    """
    for cand in (ticker, YFINANCE_TO_SIMFIN.get(ticker)):
        if not cand:
            continue
        if cand in level_values:
            return cand
        delisted = f"{cand}_delisted"
        if delisted in level_values:
            return delisted
    return None


def _latest_simfin_row(statement: pd.DataFrame, ticker: str,
                       as_of: pd.Timestamp) -> pd.Series | None:
    """Return the most recent statement row published on or before ``as_of``."""
    key = _resolve_simfin_ticker(statement.index.get_level_values("Ticker"),
                                 ticker)
    if key is None:
        return None
    rows = statement.xs(key, level="Ticker").reset_index()
    pub = pd.to_datetime(rows["Publish Date"], errors="coerce")
    rows = rows[pub <= as_of]
    if rows.empty:
        return None
    return rows.sort_values("Publish Date").iloc[-1]


def _fundamentals_from_yfinance(ticker: str,
                                as_of: pd.Timestamp) -> dict | None:
    """Fallback: pull the latest fundamentals at or before ``as_of`` via yfinance.

    Used for names SimFin does not cover — chiefly financial-sector companies
    (JPM, BAC, WFC, GS, ...), whose statement structure SimFin omits. Pulls the
    *quarterly* statements to match SimFin's granularity.

    Caveat: yfinance only carries a few years of recent history (roughly the
    last ~5), so requests dated before that window return ``None`` even for
    covered names. yfinance also exposes no publish date, only the fiscal period
    end, so this path cannot model report lag; the caller is warned accordingly.
    """
    import yfinance as yf

    out: dict = {}
    tk = yf.Ticker(ticker)
    for label, frame in (("income", tk.quarterly_financials),
                         ("balance", tk.quarterly_balance_sheet),
                         ("cashflow", tk.quarterly_cashflow)):
        if frame is None or frame.empty:
            continue
        cols = [c for c in frame.columns if pd.Timestamp(c) <= as_of]
        if not cols:
            continue
        col = max(cols, key=lambda c: pd.Timestamp(c))
        out["report_date"] = pd.Timestamp(col)
        for field, val in frame[col].items():
            if pd.notna(val):
                out[str(field)] = val
    return out or None


# Index/identifier columns that are metadata rather than financial line items.
_SIMFIN_META = {
    "SimFinId", "Currency", "Fiscal Year", "Fiscal Period",
    "Report Date", "Publish Date", "Restated Date", "Source", "TTM",
}


def get_fundamentals(ticker: str, date: DateLike) -> dict:
    """Return the most recent fundamentals known as of ``date`` for a ticker.

    Look-ahead bias is avoided by filtering on SimFin's *Publish Date* (when the
    statement became public), not the fiscal period end. Income, balance-sheet
    and cash-flow line items are merged into one flat dict. If SimFin has no
    coverage, falls back to yfinance and logs a warning.

    Args:
        ticker: The company ticker (any common format).
        date: The as-of date; only data published on or before this is used.

    Returns:
        A dict of fundamental fields, including ``report_date`` and (for SimFin)
        ``publish_date``. Empty dict if no data is available from either source.
    """
    norm = normalize_ticker(ticker)
    as_of = pd.Timestamp(date)
    bulk = _load_simfin_bulk()

    out: dict = {}
    report_date = None
    publish_date = None
    for statement in bulk.values():
        row = _latest_simfin_row(statement, norm, as_of)
        if row is None:
            continue
        report_date = row.get("Report Date", report_date)
        publish_date = row.get("Publish Date", publish_date)
        for field, val in row.items():
            if field in _SIMFIN_META or pd.isna(val):
                continue
            out[str(field)] = val

    if out:
        out["report_date"] = report_date
        out["publish_date"] = publish_date
        out["source"] = "simfin"
        return out

    warnings.warn(f"Using yfinance fallback for {norm} (not in SimFin)")
    fallback = _fundamentals_from_yfinance(norm, as_of)
    if fallback:
        fallback["source"] = "yfinance"
        return fallback
    return {}


def get_simfin_tickers() -> set[str]:
    """Return the set of symbols available across the loaded SimFin statements.

    Triggers the (cached) bulk load on first call. Returns an empty set if the
    SimFin download was unavailable, in which case every name falls back to
    yfinance.
    """
    bulk = _load_simfin_bulk()
    tickers: set[str] = set()
    for statement in bulk.values():
        tickers.update(statement.index.get_level_values("Ticker"))
    return tickers


def missing_from_simfin(tickers: Iterable[str]) -> list[str]:
    """Return the normalized tickers in ``tickers`` that SimFin does not cover.

    Coverage accounts for ``YFINANCE_TO_SIMFIN`` aliases and SimFin's
    ``_delisted`` suffix, so e.g. ``GOOGL`` is *not* reported missing. The result
    is logged as well, to flag names that will use the yfinance fallback.
    """
    available = get_simfin_tickers()
    if not available:
        return sorted({normalize_ticker(t) for t in tickers})
    index = pd.Index(available)
    missing = sorted({
        normalize_ticker(t) for t in tickers
        if _resolve_simfin_ticker(index, normalize_ticker(t)) is None
    })
    if missing:
        logger.info("%d/%d tickers not in SimFin (will use yfinance fallback): "
                    "%s%s", len(missing), len(set(map(normalize_ticker, tickers))),
                    ", ".join(missing[:15]),
                    " ..." if len(missing) > 15 else "")
    return missing


def summarize_fundamentals_coverage(tickers: Iterable[str],
                                    date: DateLike) -> dict[str, list[str]]:
    """Fetch fundamentals for every ticker and log a one-line coverage summary.

    Splits the universe into SimFin-served, yfinance-fallback-served, and
    no-coverage buckets as of ``date`` and logs the totals in the form::

        Fundamentals coverage: X/Y via SimFin, Z via yfinance fallback, W none

    Note this calls :func:`get_fundamentals` for each name, so missing (mostly
    financial-sector) tickers trigger a yfinance network request.

    Returns:
        A dict mapping ``"simfin"``, ``"yfinance"`` and ``"none"`` to the sorted
        lists of normalized tickers that fell into each bucket.
    """
    norm = sorted({normalize_ticker(t) for t in tickers})
    buckets: dict[str, list[str]] = {"simfin": [], "yfinance": [], "none": []}
    for t in norm:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fund = get_fundamentals(t, date)
        buckets[fund.get("source", "none") if fund else "none"].append(t)

    total = len(norm)
    logger.info(
        "Fundamentals coverage as of %s: %d/%d via SimFin, %d via yfinance "
        "fallback, %d with no coverage",
        pd.Timestamp(date).date(), len(buckets["simfin"]), total,
        len(buckets["yfinance"]), len(buckets["none"]),
    )
    if buckets["none"]:
        logger.info("No coverage (history predates available data): %s%s",
                    ", ".join(buckets["none"][:15]),
                    " ..." if len(buckets["none"]) > 15 else "")
    return buckets


# Columns the value/quality factors need, by statement. TTM items are summed
# over the trailing four quarters; point-in-time items take the latest quarter.
_TTM_NET_INCOME = "Net Income"
_TTM_OCF = "Net Cash from Operating Activities"
_BOOK_EQUITY = "Total Equity"
_TOTAL_LIABILITIES = "Total Liabilities"
_TOTAL_ASSETS = "Total Assets"


def get_fundamentals_frame(tickers: Iterable[str], date: DateLike,
                           n_ttm: int = 4) -> pd.DataFrame:
    """Cross-sectional fundamentals panel for many tickers as of one date.

    Assembles, for a whole universe at a single as-of date, the inputs the value
    and quality factors need — efficiently (a few grouped passes over the bulk
    data rather than a per-ticker slice). Look-ahead is avoided by filtering on
    SimFin's *Publish Date*: only statements public on or before ``date`` count.

    For each ticker it returns trailing-twelve-month (TTM) net income and
    operating cash flow — each the sum of the last ``n_ttm`` quarters, and only
    when a full ``n_ttm`` quarters are available so the figures are comparable
    across names — plus the most recent quarter's book equity, total
    liabilities, total assets and diluted share count.

    Tickers SimFin does not cover (chiefly financial-sector names) are simply
    absent from the result, so callers can exclude them from fundamental factors
    while still scoring them on price-only factors (momentum, low-vol).

    Args:
        tickers: Iterable of ticker symbols (any common format).
        date: As-of date; only statements published on or before it are used.
        n_ttm: Number of trailing quarters summed for TTM flow items.

    Returns:
        A DataFrame indexed by normalized ticker with columns
        ``ttm_net_income``, ``ttm_ocf``, ``book_equity``, ``total_liabilities``,
        ``total_assets``, ``shares`` and ``report_date``. Empty if SimFin data
        is unavailable.
    """
    as_of = pd.Timestamp(date)
    bulk = _load_simfin_bulk()
    if not bulk:
        return pd.DataFrame()

    norms = {normalize_ticker(t) for t in tickers}
    available: set[str] = set()
    for statement in bulk.values():
        available |= set(statement.index.get_level_values("Ticker"))

    # Map each SimFin symbol we will keep back to the requested normalized name,
    # honoring aliases (GOOGL->GOOG) and the _delisted suffix.
    key_to_norm: dict[str, str] = {}
    for n in norms:
        alias = YFINANCE_TO_SIMFIN.get(n)
        for cand in (n, alias, f"{n}_delisted",
                     f"{alias}_delisted" if alias else None):
            if cand and cand in available:
                key_to_norm[cand] = n
                break
    if not key_to_norm:
        return pd.DataFrame()

    def _published(name: str) -> pd.DataFrame:
        """Rows of statement ``name`` for our tickers, published by ``as_of``."""
        statement = bulk.get(name)
        if statement is None:
            return pd.DataFrame()
        df = statement.reset_index()
        df = df[df["Ticker"].isin(key_to_norm)]
        pub = pd.to_datetime(df["Publish Date"], errors="coerce")
        df = df[pub <= as_of]
        return df.sort_values(["Ticker", "Report Date"])

    def _ttm(name: str, col: str) -> pd.Series:
        """Sum of ``col`` over the last ``n_ttm`` quarters (NaN if < n_ttm)."""
        df = _published(name)
        if df.empty or col not in df.columns:
            return pd.Series(dtype=float)
        last = df.groupby("Ticker").tail(n_ttm)
        grp = last.groupby("Ticker")[col]
        total = grp.sum(min_count=n_ttm)        # NaN unless n_ttm values present
        full = grp.count() >= n_ttm
        return total.where(full)

    def _latest(name: str, cols: list[str]) -> pd.DataFrame:
        """Most recent published quarter's ``cols`` per ticker."""
        df = _published(name)
        if df.empty:
            return pd.DataFrame(columns=cols)
        present = [c for c in cols if c in df.columns]
        return df.groupby("Ticker")[present].last()

    income_latest = _latest("income", ["Shares (Diluted)", "Shares (Basic)",
                                       "Report Date"])
    shares = pd.Series(dtype=float)
    if not income_latest.empty:
        shares = income_latest.get("Shares (Diluted)", pd.Series(dtype=float))
        basic = income_latest.get("Shares (Basic)", pd.Series(dtype=float))
        shares = shares.where(shares.notna() & (shares > 0), basic)

    balance_latest = _latest("balance", [_BOOK_EQUITY, _TOTAL_LIABILITIES,
                                         _TOTAL_ASSETS])

    frame = pd.DataFrame({
        "ttm_net_income": _ttm("income", _TTM_NET_INCOME),
        "ttm_ocf": _ttm("cashflow", _TTM_OCF),
        "book_equity": balance_latest.get(_BOOK_EQUITY, pd.Series(dtype=float)),
        "total_liabilities": balance_latest.get(_TOTAL_LIABILITIES,
                                                pd.Series(dtype=float)),
        "total_assets": balance_latest.get(_TOTAL_ASSETS, pd.Series(dtype=float)),
        "shares": shares,
        "report_date": income_latest.get("Report Date", pd.Series(dtype="datetime64[ns]")),
    })
    if frame.empty:
        return frame
    frame.index = frame.index.map(key_to_norm)
    frame.index.name = "ticker"
    # Collapse any alias collisions (e.g. GOOG/GOOGL) to one row per name.
    return frame[~frame.index.duplicated(keep="first")]


# --------------------------------------------------------------------------- #
# VIX and risk-free rate
# --------------------------------------------------------------------------- #
def _download_index_close(symbol: str, start: DateLike,
                          end: DateLike) -> pd.Series:
    """Download a single index/quote's daily close as a Series."""
    import yfinance as yf

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = yf.download(symbol, start=start, end=end, progress=False,
                          auto_adjust=False)
    if raw is None or raw.empty:
        return pd.Series(dtype=float, name=symbol)
    close = raw["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    return close.rename(symbol)


def get_vix(start: DateLike, end: DateLike,
            force_refresh: bool = False) -> pd.Series:
    """Return the daily VIX close (^VIX), cached to ``data/vix.parquet``.

    Args:
        start: First date (inclusive).
        end: Last date (inclusive).
        force_refresh: If True, re-download instead of using the cache.

    Returns:
        A Series of VIX closing levels indexed by date, restricted to the range.
    """
    _ensure_dirs()
    cache_path = DATA_DIR / "vix.parquet"
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)

    if cache_path.exists() and not force_refresh:
        series = pd.read_parquet(cache_path)["VIX"]
        if series.index.min() <= start_ts and series.index.max() >= end_ts:
            return series.loc[start_ts:end_ts]

    series = _download_index_close("^VIX", start_ts, end_ts).rename("VIX")
    series.to_frame().to_parquet(cache_path)
    return series.loc[start_ts:end_ts]


def get_risk_free_rate(start: DateLike, end: DateLike,
                       force_refresh: bool = False) -> pd.Series:
    """Return the daily 3-month T-bill yield as a decimal, cached to parquet.

    yfinance's ^IRX is the 13-week Treasury bill yield quoted in annualized
    percent; this divides by 100 to return a decimal (e.g. 1.5% -> 0.015).

    Args:
        start: First date (inclusive).
        end: Last date (inclusive).
        force_refresh: If True, re-download instead of using the cache.

    Returns:
        A Series of annualized risk-free rates (decimal) indexed by date.
    """
    _ensure_dirs()
    cache_path = DATA_DIR / "risk_free_rate.parquet"
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)

    if cache_path.exists() and not force_refresh:
        series = pd.read_parquet(cache_path)["risk_free_rate"]
        if series.index.min() <= start_ts and series.index.max() >= end_ts:
            return series.loc[start_ts:end_ts]

    series = (_download_index_close("^IRX", start_ts, end_ts) / 100.0)
    series = series.rename("risk_free_rate")
    series.to_frame().to_parquet(cache_path)
    return series.loc[start_ts:end_ts]
