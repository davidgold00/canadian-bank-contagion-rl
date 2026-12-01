"""Fetch and validate the latest completed observations, then update the model-derived view."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from threading import Lock
from zoneinfo import ZoneInfo

import numpy as np

from src.data.boc_valet import BOC_SERIES, download_boc_series
from src.data.market_data import download_market_data
from src.portfolio.allocation_policy import bank_node_stress
from src.portfolio.portfolio_constraints import constraint_diagnostics
from src.portfolio.regime_detection import regime_label
from src.research.case import (
    COMPONENTS, RISK_CORRELATION_LOOKBACK, allocation_rows, editorial, mandate, review_status,
    run_cvar_portfolio, score_evidence, solve, summarize_solution,
)
from src.research.provenance import ASSETS, TRADABLES, object_id, prepare_dataset, utcnow
from src.research.signal_evidence import score_record
from src.simulation.review_scenarios import BANKS, scenario_evidence

TORONTO = ZoneInfo("America/Toronto")
SESSION_BUFFER = time(17)
MAX_AGE_DAYS = 7


@dataclass(frozen=True)
class RefreshReference:
    """Scope of the saved research that determines the live replay and comparison dates."""

    history_start: str
    portfolio_start: str
    frozen_through: str
    published_through: str

    @classmethod
    def from_case(cls, case: dict) -> RefreshReference:
        """Use the saved source coverage and frozen portfolio dates."""
        return cls(case["provenance"]["quality"]["first_date"], case["results"]["start"],
                   case["results"]["end"], case["manifest"]["feature_date"])


class RefreshUnavailable(RuntimeError):
    """A provider or freshness check could not supply complete evidence."""


def completed_through(now: datetime) -> date:
    """Exclude today's provisional bars until an hour after the Toronto equity close."""
    market_now = now.astimezone(TORONTO)
    return market_now.date() - timedelta(days=market_now.time() < SESSION_BUFFER)


def _fetch_inputs(reference: RefreshReference, cutoff: date, directory: Path) -> None:
    # The Vercel function filesystem permits provider caching under /tmp.
    import yfinance
    yfinance.set_tz_cache_location(str(Path(gettempdir()) / "northern-signal-yfinance"))
    with ThreadPoolExecutor(max_workers=2) as providers:
        market = providers.submit(
            download_market_data, [*TRADABLES, "^VIX"],
            start=reference.history_start, end=(cutoff + timedelta(days=1)).isoformat(),
            output=directory / "market.csv", completed_through=cutoff,
        )
        macro = providers.submit(
            download_boc_series, BOC_SERIES, output=directory / "macro.csv",
            start_date=reference.history_start, end_date=cutoff.isoformat(),
        )
        for task, source in ((market, "Yahoo Finance"), (macro, "Bank of Canada Valet")):
            try:
                task.result()
            except Exception as exc:
                raise RefreshUnavailable(f"{source} could not provide the complete input series.") from exc


def update_observations(reference: RefreshReference, now: datetime | None = None) -> dict:
    """Run the existing market, risk and CVaR pipeline against fresh provider inputs."""
    now = now or datetime.now(timezone.utc)
    cutoff = completed_through(now)
    with TemporaryDirectory(prefix="northern-refresh-") as temp:
        directory = Path(temp)
        _fetch_inputs(reference, cutoff, directory)
        try:
            prices, features, provenance = prepare_dataset(
                directory / "market.csv", directory / "macro.csv", directory / "dataset")
        except ValueError as exc:
            raise RefreshUnavailable("The market and macro observations failed the completeness checks.") from exc

    first, latest = prices.index[0].date(), prices.index[-1].date()
    if first > date.fromisoformat(reference.history_start) + timedelta(days=MAX_AGE_DAYS):
        raise RefreshUnavailable("The market feed did not include enough historical coverage.")
    if latest < date.fromisoformat(reference.published_through) or (cutoff - latest).days > MAX_AGE_DAYS:
        raise RefreshUnavailable("The data providers did not supply a recent complete market session.")
    if latest > cutoff:
        raise RefreshUnavailable("The market feed returned a session that has not closed.")

    feature_date = latest.isoformat()
    score = float(features.contagion_risk_score.iloc[-1])
    history = [{"date": day.date().isoformat(), "score": float(value)}
               for day, value in features.contagion_risk_score.tail(21).items()]
    components, coverage = score_evidence(features)
    if int(coverage.iloc[-1]) < len(COMPONENTS):
        raise RefreshUnavailable("The latest session is missing a stress indicator.")
    correlations = prices[BANKS].pct_change(fill_method=None).tail(RISK_CORRELATION_LOOKBACK).corr()
    mean_correlation = float(correlations.to_numpy()[~np.eye(len(BANKS), dtype=bool)].mean())

    run = run_cvar_portfolio(prices, features, reference.portfolio_start, feature_date)
    held = np.asarray(run["weights"][-1])
    proposal = solve(prices, features, held)
    target = summarize_solution(proposal, prices)
    limits = mandate(score)
    checks = constraint_diagnostics(proposal.weights, limits).to_dict("records")
    guidance = editorial(score)
    review = review_status(True, target["diagnostics"].get("status") == "optimal",
                           all(check["Status"] == "Pass" for check in checks), target["weights"][-1], guidance)
    sources = {name: {"provider": provenance[name]["provider"],
                      "retrieved_at": provenance[name]["retrieved_at"],
                      "last_observation": provenance[name]["quality"]["last_observation"],
                      "sha256": provenance[name]["sha256"]}
               for name in ("market", "macro")}
    return {
        "schema_version": 1,
        "refresh_id": "live-" + object_id(provenance["hashes"]),
        "checked_at": utcnow(),
        "feature_date": feature_date,
        "frozen_through": reference.frozen_through,
        "sources": sources,
        "macro_dates_used": provenance["last_macro_dates_used"],
        "macro": {name: float(features[name].iloc[-1]) for name in BOC_SERIES},
        "score": score,
        "history": history,
        "score_record": score_record(features.loc[coverage == len(COMPONENTS), "contagion_risk_score"]),
        "regime": regime_label(score),
        "components": components,
        "bank_stress": bank_node_stress(features, BANKS).to_dict(),
        "correlations": correlations.to_dict(),
        "correlation_lookback": RISK_CORRELATION_LOOKBACK,
        "mean_correlation": mean_correlation,
        "scenarios": scenario_evidence(prices),
        "portfolio": {
            "start": run["start"], "initial_capital": run["capital"], "value": run["metrics"]["ending_value"],
            "cash": float(held[ASSETS.index("cash")]), "target_cash": target["weights"][-1],
            "target_daily_shortfall": target["daily_cvar_95"], "allocation": allocation_rows(held, target["weights"]),
            "max_drawdown": run["metrics"]["max_drawdown"],
            "constraints": checks,
            "cash_limits": {"min": limits.min_cash_weight, "max": limits.max_cash_weight},
            "review": review, "cash_guidance": guidance["cash_text"],
        },
    }


class LiveRefreshAgent:
    """Recheck providers on each request and share an update already in progress."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._pending: dict[RefreshReference, Future] = {}

    def refresh(self, reference: RefreshReference) -> dict:
        """Return the current provider check without touching the saved backtest."""
        with self._lock:
            pending = self._pending.get(reference)
            start = pending is None
            if start:
                pending = Future()
                self._pending[reference] = pending
        if start:
            try:
                pending.set_result(update_observations(reference))
            except BaseException as error:
                pending.set_exception(error)
            finally:
                with self._lock:
                    self._pending.pop(reference)
        return pending.result()
