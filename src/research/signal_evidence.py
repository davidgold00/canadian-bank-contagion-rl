"""Historical comparisons for the stress score and the ZEB reference portfolio."""
from __future__ import annotations

import numpy as np

from src.portfolio.regime_detection import regime_label
from .execution import simulate
from .results import summarize_run


def score_record(scores) -> dict:
    """Describe the latest score among earlier sessions with complete indicators."""
    previous = scores.iloc[:-1]
    latest = float(scores.iloc[-1])
    return {
        "history": [{"date": day.date().isoformat(), "score": float(value)} for day, value in scores.items()],
        "prior_sessions": len(previous),
        "pct_below": float((previous < latest).mean()) if len(previous) else None,
        "median": float(previous.median()) if len(previous) else None,
    }


def stress_outcomes(scores, complete, classifier: dict) -> dict:
    """Count five-session outcomes on the archived panel and the exact held-out dates."""
    horizon = classifier["protocol"]["horizon_observations"]
    threshold = classifier["threshold"]
    future = scores.shift(-horizon)
    eligible = complete & complete.shift(-horizon, fill_value=False)
    dates = classifier["test_prediction_dates"]
    test = scores.loc[dates]
    test_future = future.loc[dates]
    test_dates = scores.index.to_series().shift(-horizon).loc[dates].dt.strftime("%Y-%m-%d").tolist()
    if test_dates != classifier["test_outcome_dates"] or (test_future >= threshold).astype(int).tolist() != classifier["test_labels"]:
        raise ValueError("Forward stress labels differ from the frozen classifier evaluation")

    def summarize(current, outcome):
        bands = current.map(regime_label)
        groups = {"All sessions": current.index}
        groups.update({band: current.index[bands == band] for band in ("Low", "Moderate", "High", "Severe")})
        return {
            "start": current.index[0].date().isoformat(),
            "end": current.index[-1].date().isoformat(),
            "bands": {band: {"sessions": len(index), "elevated": int((outcome.loc[index] >= threshold).sum())}
                      for band, index in groups.items()},
        }

    return {
        "horizon": horizon, "threshold": threshold,
        "history": summarize(scores.loc[eligible], future.loc[eligible]),
        "test": summarize(test, test_future),
        "last_test_outcome": test_dates[-1],
    }


def zeb_reference(prices, features, results: dict) -> dict | None:
    """Buy ZEB at the first next-close fill on the frozen portfolio calendar."""
    ticker = "ZEB.TO"
    if ticker not in prices:
        return None
    panel = prices.loc[results["start"]:results["end"], [ticker]]
    if panel[ticker].isna().any():
        return None
    if not np.isfinite(panel[ticker]).all() or (panel[ticker] <= 0).any():
        raise ValueError("Invalid ZEB adjusted close in the matched period")
    dates = panel.index.strftime("%Y-%m-%d").tolist()
    if len(dates) != results["intervals"] + 1:
        raise ValueError("ZEB does not match the frozen portfolio calendar")
    run = simulate(panel, features, dates[0], dates[-1], lambda p, f, w: [1, 0],
                   assets=[ticker, "cash"], frequency=len(dates), capital=results["capital"])
    stressed = np.zeros(len(dates) - 1, dtype=bool)
    for window in results["windows"]:
        stressed[window["start_index"]:window["end_index"]] = True
    return {
        "ticker": ticker,
        "metrics": summarize_run(run, stressed, dates, results["windows"]),
        "ledger": run["ledger"],
        "fill": run["targets"][0]["execution_date"],
        "adjusted_price_sha256": results["input_hashes"]["prices"],
    }
