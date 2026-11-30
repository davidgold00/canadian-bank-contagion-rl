"""Matched-period portfolio and stress diagnostics derived from frozen research ledgers."""
from __future__ import annotations

import json
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd

from src.portfolio.regime_detection import regime_label
from .execution import simulate
from .provenance import ASSETS, TRADABLES, digest

CVAR = "CVaR portfolio"
PPO = "PPO agent"
BANKS = "Equal-weight Big Six"
LABELS = {
    "CVaR paper mandate": CVAR,
    "Equal-weight feasible": "Equal-weight feasible",
    "Development-fixed allocation": "Development-fixed allocation",
    "XFN buy-and-hold (costed)": "XFN buy and hold",
    "XIU buy-and-hold (costed)": "XIU buy and hold",
    "Cash (zero interest)": "Cash",
}


def stress_window(nav: np.ndarray, dates: list[str], start: int, stop: int) -> dict:
    """Measure local drawdown through the final interval and first recovery of its peak."""
    path = nav[start:stop + 1]
    peaks = np.maximum.accumulate(path)
    drawdowns = path / peaks - 1
    trough = int(drawdowns.argmin())
    recovery = np.flatnonzero(nav[start + trough:] >= peaks[trough])
    recovered = int(recovery[0]) if len(recovery) else None
    return {
        "max_drawdown": float(drawdowns[trough]),
        "trough_date": dates[start + trough],
        "recovery_sessions": recovered,
        "recovery_date": dates[start + trough + recovered] if recovered is not None else None,
    }


def summarize_run(run: dict, stressed: np.ndarray, dates: list[str], windows: list[dict]) -> dict:
    """Summarize the frozen metrics and the exposure actually held over each return interval."""
    if [r["date"] for r in run["ledger"]] != dates or len(run["weights"]) != len(dates):
        raise ValueError("Ledger and holdings must match the frozen trading calendar")
    weights = np.asarray(run["weights"][:-1])
    exposure = 1 - weights[:, run["assets"].index("cash")]
    nav = np.array([r["portfolio_value"] for r in run["ledger"]])
    returns = np.array([r["daily_return"] for r in run["ledger"]])
    downside = np.sqrt(np.mean(np.minimum(returns, 0) ** 2))
    metrics = run["metrics"]
    row = {key: metrics[key] for key in ("cumulative_return", "cagr", "volatility", "sharpe",
                                         "max_drawdown", "daily_cvar_95", "average_turnover", "ending_value")}
    row.update(sortino=float(np.sqrt(252) * returns.mean() / downside) if downside > 0 else None,
               average_exposure=float(exposure.mean()),
               stress_exposure=float(exposure[stressed].mean()) if stressed.any() else None,
               other_exposure=float(exposure[~stressed].mean()) if (~stressed).any() else None)
    row["windows"] = []
    for window in windows:
        start, stop = window["start_index"], window["end_index"]
        row["windows"].append({
            "average_exposure": float(exposure[start:stop].mean()),
            **stress_window(nav, dates, start, stop),
        })
    return row


def generate_results(dataset: Path, evaluation: Path) -> dict:
    """Use the frozen comparison, every PPO test run and one matched Big Six reference."""
    dataset, evaluation = Path(dataset), Path(evaluation)
    frozen = json.loads((evaluation / "portfolio-evaluation.json").read_text())
    classifier = json.loads((evaluation / "classifier.json").read_text())
    for key in ("prices", "features"):
        if digest(dataset / f"{key}.csv") != frozen["input_hashes"][key]:
            raise ValueError(f"{key} differs from the frozen comparison")
    if classifier["protocol"] != frozen["protocol"]:
        raise ValueError("Classifier and portfolio evaluation protocols differ")
    prices = pd.read_csv(dataset / "prices.csv", index_col=0, parse_dates=True)
    features = pd.read_csv(dataset / "features.csv", index_col=0, parse_dates=True)
    runs = frozen["benchmarks"]
    standard = runs["CVaR paper mandate"]
    dates = [row["date"] for row in standard["ledger"]]
    scores = features.loc[pd.to_datetime(dates[:-1]), "contagion_risk_score"]
    if not np.isfinite(scores).all():
        raise ValueError("Missing score on the matched decision calendar")
    stressed = scores.map(regime_label).isin(["High", "Severe"]).to_numpy()
    windows = []
    for is_stress, group in groupby(range(len(stressed)), key=stressed.__getitem__):
        if is_stress:
            indices = list(group)
            first, stop = indices[0], indices[-1] + 1
            windows.append({"start_index": first, "end_index": stop,
                            "start": dates[first], "last_signal": dates[stop - 1],
                            "end": dates[stop], "sessions": stop - first})
    # This supplemental benchmark is fully invested in the six banks. It uses the
    # existing ledger, with identical fill timing, execution costs and trade threshold.
    target = np.array([1 / len(TRADABLES[:6]) if asset in TRADABLES[:6] else 0 for asset in ASSETS])
    bank_run = simulate(prices, features, dates[0], dates[-1], lambda p, f, w: target)
    portfolios = [(CVAR, standard)]
    manifest = frozen["ppo"]
    selected = manifest["selected_seed"] if manifest else None
    for candidate in (manifest or {}).get("candidates", []):
        seed = candidate["seed"]
        run = json.loads((evaluation / "ppo" / f"test-seed-{seed}.json").read_text())
        if run["artifact_sha256"] != candidate["sha256"] or run["metrics"] != candidate["test_metrics"]:
            raise ValueError(f"Seed {seed} differs from the frozen model evidence")
        if seed == selected and run != runs["PPO corrected comparator"]:
            raise ValueError("Selected seed ledger differs from the reported comparator")
        portfolios.append((f"{PPO} (seed {seed})", run))
    portfolios.append((BANKS, bank_run))
    portfolios.extend((label, runs[key]) for key, label in LABELS.items() if label != CVAR)
    rows = []
    for name, run in portfolios:
        if run["capital"] != standard["capital"]:
            raise ValueError("Starting capital differs across portfolios")
        rows.append({"name": name, "seed": run.get("seed"), **summarize_run(run, stressed, dates, windows)})
    return {"kind": "Historical backtest of simulated paper portfolios", "evaluation_id": frozen["id"],
            "input_hashes": frozen["input_hashes"], "start": dates[0], "end": dates[-1],
            "capital": standard["capital"], "selected_seed": selected, "windows": windows,
            "stress_sessions": int(stressed.sum()), "intervals": len(stressed), "rows": rows,
            "classifier": {"selected": classifier["selected_model"], "test": classifier["test"],
                           "horizon_observations": classifier["protocol"]["horizon_observations"],
                           "partition": classifier["partitions"]["test"]}}
