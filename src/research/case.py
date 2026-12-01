"""Build the dated proposal and attach the frozen historical evidence."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import subprocess

import numpy as np
from numpy.typing import ArrayLike
import pandas as pd

from src.portfolio.allocation_policy import bank_node_stress
from src.portfolio.cvar_optimizer import CVaROptimizationResult, optimize_cvar_portfolio
from src.portfolio.portfolio_constraints import PortfolioConstraints, constraint_diagnostics
from src.portfolio.regime_detection import regime_constraints, regime_label
from src.simulation.review_scenarios import BANKS, PRESETS, scenario_evidence, scenario_network, scenario_paths
from .execution import CloseLedger, METHOD as EXECUTION_METHOD, ObservationSpec, constrained_ppo, simulate
from .provenance import (ASSETS, TRADABLES, digest, object_id, utcnow, verify_case_evidence,
                         verify_prepared_dataset, write_json)
from .signal_evidence import score_record, stress_outcomes, zeb_reference

COMPONENTS = [
    ("Bank volatility", "avg_bank_vol_21d", "annualized volatility", "21 sessions"),
    ("Bank correlation", "avg_pairwise_corr_63d", "correlation", "63 sessions"),
    ("Financials drawdown", "XFN.TO_drawdown_63d", "return below recent peak", "63 sessions"),
    ("Global volatility", "VIX_level", "VIX index", "daily level"),
    ("Yield-curve inversion", "slope_10y_2y", "percentage-point slope", "latest lagged observation"),
]
CVAR_CONFIGURATION = dict(
    confidence_level=.95,
    lookback_window=126,
    risk_aversion=6.,
    cvar_penalty=8.,
    volatility_penalty=1.,
    turnover_penalty=.20,
    contagion_penalty=.80,
    graph_penalty_strength=.40,
)
CVAR_FREQUENCY = 10
RISK_CORRELATION_LOOKBACK = 63
SCORE_HISTORY_LENGTH = 252


def mandate(score: float) -> PortfolioConstraints:
    """Apply the existing regime limits within the CVaR portfolio mandate."""
    regime = regime_constraints(score)
    return PortfolioConstraints(
        max_single_name_weight=min(.20, regime["max_single_name_weight"]),
        max_bank_exposure=min(.70, regime["max_bank_exposure"]),
        min_cash_weight=max(.04, regime["min_cash_weight"]),
        max_cash_weight=.60,
    )


def solve(prices: pd.DataFrame, features: pd.DataFrame, previous: ArrayLike,
          **changes: float) -> CVaROptimizationResult:
    """Solve the mandate with the supplied prior holdings and optional diagnostic overrides."""
    options = {
        **CVAR_CONFIGURATION,
        "constraints": mandate(float(features.contagion_risk_score.iloc[-1])),
        "previous_weights": pd.Series(previous, index=ASSETS),
        **changes,
    }
    return optimize_cvar_portfolio(prices, features, assets=ASSETS, **options)


def score_evidence(features: pd.DataFrame) -> tuple[list[dict], pd.Series]:
    """Describe the component rankings already used in the published score."""
    available = []
    rank_columns = {}
    for label, column, unit, window in COMPONENTS:
        if column not in features:
            continue
        raw = features[column]
        transformed = raw
        if column == "slope_10y_2y":
            transformed = (-raw).clip(lower=0)
        elif "drawdown" in column:
            transformed = raw.abs()
        ranks = transformed.expanding().rank(pct=True)
        rank_columns[label] = ranks
        if pd.notna(ranks.iloc[-1]):
            available.append({
                "component": label, "feature": column, "raw": float(raw.iloc[-1]),
                "unit": unit, "window": window, "transformed": float(transformed.iloc[-1]),
                "percentile": float(100 * ranks.iloc[-1]), "history_observations": int(raw.notna().sum()),
            })
    for row in available:
        row["weight"] = 1 / len(available)
        row["contribution"] = row["percentile"] / len(available)
    count = pd.DataFrame(rank_columns, index=features.index).notna().sum(axis=1)
    return sorted(available, key=lambda row: -row["contribution"]), count


def editorial(score: float) -> dict:
    """Return the existing review guidance for the indicated risk regime."""
    if score < 30:
        return {"cash_min": .05, "cash_max": None, "cash_text": "5–10% minimum guidance; no hard upper bound",
                "bank_text": "65–75% editorial range"}
    if score < 60:
        return {"cash_min": .10, "cash_max": .15, "cash_text": "10–15%", "bank_text": "50–65% editorial range"}
    if score < 80:
        return {"cash_min": .20, "cash_max": .35, "cash_text": "20–35%", "bank_text": "35–50% editorial range"}
    return {"cash_min": .35, "cash_max": None, "cash_text": "35–50%+; no hard upper bound",
            "bank_text": "20–35% editorial range"}


def review_status(verified: bool, compatible: bool, constraints_pass: bool, cash: float,
                  guidance: dict) -> dict:
    """Evaluate the evidence and cash guidance for an indicative research proposal."""
    reasons = []
    if not verified:
        reasons.append("Input provenance is incomplete.")
    if not compatible:
        reasons.append("Proposal method or artifact identity is incomplete.")
    if not constraints_pass:
        reasons.append("The proposal does not satisfy its model constraints.")
    below = cash < guidance["cash_min"] - 1e-6
    above = guidance["cash_max"] is not None and cash > guidance["cash_max"] + 1e-6
    if below or above:
        reasons.append(f"Proposal cash {cash:.1%} lies outside editorial guidance {guidance['cash_text']}.")
    if below:
        gap = (guidance["cash_min"] - cash) * 100
        reasons.append(f"Cash is {gap:.1f} percentage points below the editorial lower bound.")
    if not (verified and compatible and constraints_pass):
        status = "Blocked — evidence incomplete"
    elif below or above:
        status = "Held for review — guidance conflict"
    else:
        status = "Ready for research review"
    return {
        "status": status,
        "reasons": reasons or ["Model constraints and the specified cash guidance are satisfied."],
        "economic_exposure": "Not assessable — verified ETF look-through unavailable",
        "meaning": "A research-review disposition, not investment approval.",
        "next_evidence": [
            "Dated ETF holdings are needed to assess economic bank and issuer exposure.",
            "Resolve any cash-guidance conflict before endorsing the proposal.",
            "Consider the matched historical comparison and its period limits.",
        ],
    }


def allocation_rows(current: ArrayLike, target: ArrayLike) -> list[dict]:
    """Report each asset's difference, showing cash as a funding balance."""
    rows = []
    actions = {-1: "SELL", 0: "HOLD", 1: "BUY"}
    cash_actions = {-1: "Decrease cash", 0: "No material cash change", 1: "Increase cash"}
    trade_threshold = CloseLedger().threshold
    for asset, actual, proposed in zip(ASSETS, current, target, strict=True):
        delta = float(proposed - actual)
        direction = int(delta > .001) - int(delta < -.001)
        labels = cash_actions if asset == "cash" else actions
        rows.append({"asset": asset, "current": float(actual), "target": float(proposed), "delta": delta,
                     "action": labels[direction],
                     "trade_threshold_met": asset != "cash" and abs(delta) >= trade_threshold})
    return sorted(rows, key=lambda row: (-round(abs(row["delta"]) * 100, 2), row["asset"]))


def summarize_solution(result: CVaROptimizationResult, prices: pd.DataFrame) -> dict:
    """Measure the fixed target on the historical input window used by the proposal."""
    weights = result.weights.reindex(ASSETS).to_numpy()
    returns = prices[TRADABLES].pct_change(fill_method=None).tail(CVAR_CONFIGURATION["lookback_window"]).fillna(0)
    returns["cash"] = 0
    portfolio_returns = returns[ASSETS].to_numpy() @ weights
    tail = portfolio_returns[portfolio_returns <= np.quantile(portfolio_returns, .05)]
    covariance = result.adjusted_covariance.reindex(index=ASSETS, columns=ASSETS).to_numpy()
    return {
        "weights": weights.tolist(),
        "diagnostics": {key: float(value) if isinstance(value, (float, int, np.number)) else str(value)
                        for key, value in result.diagnostics.items()},
        "expected_return": float(result.expected_returns.reindex(ASSETS) @ result.weights.reindex(ASSETS)),
        "expected_returns": result.expected_returns.to_dict(),
        "daily_cvar_95": float(-tail.mean()),
        "tail_count": len(tail),
        "sample_count": len(portfolio_returns),
        "volatility": float(np.sqrt(weights @ covariance @ weights)),
        "risk_contributions": result.risk_contributions.to_dict("records"),
    }


def validate_ppo(directory: str | Path, manifest: dict, protocol: dict) -> None:
    """Check observation schema, checkpoint hashes and correspondence with each seed's test ledger."""
    identity = manifest["identity"]
    if identity["protocol"] != protocol or identity["input_hash"] != protocol["input_hash"]:
        raise ValueError("PPO protocol/input identity mismatch")
    schema = {**manifest["schema"], "assets": tuple(manifest["schema"]["assets"]),
              "features": tuple(manifest["schema"]["features"])}
    if ObservationSpec(**schema).id != manifest["schema_id"]:
        raise ValueError("PPO schema identity mismatch")
    for candidate in manifest["candidates"]:
        checkpoint = Path(directory) / "ppo" / candidate["artifact"]
        if digest(checkpoint) != candidate["sha256"]:
            raise ValueError("PPO artifact hash mismatch")
        run = json.loads(checkpoint.with_name(f"test-seed-{candidate['seed']}.json").read_text())
        if run["artifact_sha256"] != candidate["sha256"] or run["metrics"] != candidate["test_metrics"]:
            raise ValueError("PPO ledger/model mismatch")


def _cvar_weights(prices: pd.DataFrame, features: pd.DataFrame, holdings: np.ndarray) -> np.ndarray:
    return solve(prices, features, holdings).weights.reindex(ASSETS).to_numpy()


def run_cvar_portfolio(prices: pd.DataFrame, features: pd.DataFrame, start: str, end: str) -> dict:
    """Replay the CVaR paper mandate on the given dated market and feature panel."""
    return simulate(prices, features, start, end, _cvar_weights, frequency=CVAR_FREQUENCY)


def freeze_portfolio_evaluation(dataset: str | Path, evaluation_dir: str | Path) -> dict:
    """Freeze the matched chronological comparison with the selected PPO checkpoint."""
    dataset, evaluation_dir = Path(dataset), Path(evaluation_dir)
    provenance = verify_prepared_dataset(dataset)
    classifier = json.loads((evaluation_dir / "classifier.json").read_text())
    protocol = classifier["protocol"]
    hashes = provenance["hashes"]
    if protocol["input_hash"] != hashes["features"]:
        raise ValueError("Evaluation data differs from classifier protocol")
    path = evaluation_dir / "portfolio-evaluation.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["input_hashes"] != hashes or saved["protocol"] != protocol:
            raise ValueError("Use a new evaluation directory for revised inputs or protocol")
        return saved

    prices = pd.read_csv(dataset / "prices.csv", index_col=0, parse_dates=True)
    features = pd.read_csv(dataset / "features.csv", index_col=0, parse_dates=True)
    start, end = protocol["test_start"], protocol["portfolio_evaluation_end"]
    equal = constrained_ppo(np.zeros(len(ASSETS)))
    dev_end = prices.index[prices.index < pd.Timestamp(start)][-1]
    initial_cash = CloseLedger().weights
    static = _cvar_weights(prices.loc[:dev_end], features.loc[:dev_end], initial_cash)
    benchmarks = {
        "CVaR paper mandate": run_cvar_portfolio(prices, features, start, end),
        "Equal-weight feasible": simulate(prices, features, start, end, lambda p, f, w: equal),
        "Development-fixed allocation": simulate(prices, features, start, end, lambda p, f, w: static),
    }
    for name, asset in [("XFN buy-and-hold (costed)", "XFN.TO"), ("XIU buy-and-hold (costed)", "XIU.TO"),
                        ("Cash (zero interest)", "cash")]:
        target = np.zeros(len(ASSETS))
        target[ASSETS.index(asset)] = 1
        benchmarks[name] = simulate(prices, features, start, end, lambda p, f, w, v=target: v, frequency=10**9)

    ppo = None
    ppo_path = evaluation_dir / "ppo/manifest.json"
    if ppo_path.exists():
        ppo = json.loads(ppo_path.read_text())
        validate_ppo(evaluation_dir, ppo, protocol)
        run = json.loads(ppo_path.with_name(f"test-seed-{ppo['selected_seed']}.json").read_text())
        if run["start"] != start or run["end"] != end:
            raise ValueError("PPO evaluation dates differ from frozen comparison")
        benchmarks["PPO corrected comparator"] = run

    result = {
        "id": "comparison-v2-" + object_id({"inputs": hashes, "protocol": protocol, "method": EXECUTION_METHOD}),
        "input_hashes": hashes, "protocol": protocol, "benchmarks": benchmarks, "ppo": ppo,
        "static_weights": static.tolist(), "static_fixed_on": str(dev_end.date()), "frozen_at": utcnow(),
        "dataset_reference": str(dataset),
    }
    write_json(path, result, immutable=True)
    return result


def _reward_diagnostic(prices: pd.DataFrame, cvar: dict, score: float) -> dict:
    prior = np.asarray(cvar["weights"][-2])
    last_returns = prices[TRADABLES].pct_change(fill_method=None).iloc[-1].tolist() + [0.]
    rows = []
    for label, target in [("Keep prior target", prior), ("All cash", np.r_[np.zeros(8), 1.]),
                          ("80% XFN / 20% cash", np.r_[np.zeros(6), .8, 0, .2])]:
        ledger = CloseLedger()
        ledger.values = prior * cvar["ledger"][-2]["portfolio_value"]
        ledger.peak = max(row["portfolio_value"] for row in cvar["ledger"][:-1])
        state = ledger.advance(last_returns, target)
        terms = {
            "return": state["daily_return"], "dispersion": -.20 * np.std(last_returns) * np.sqrt(252),
            "drawdown": -.30 * abs(state["drawdown"]), "turnover": -.02 * state["turnover"],
            "contagion": -.15 * score / 100, "stress": -.10 * score / 100,
            "excess": .25 * (state["daily_return"] - last_returns[6]),
        }
        rows.append({"action": label, "terms": terms, "total": float(sum(terms.values()))})
    return {"date": cvar["end"], "rows": rows,
            "scope": "Prior holdings, peak and market returns are held fixed while the queued target varies."}


def _source_tree_hash() -> str:
    extensions = {".py", ".js", ".cjs", ".css", ".json", ".yaml", ".yml", ".md"}
    sources = [path for folder in ("api", "src", "scripts", "configs", "reports", "docs", ".github")
               for path in Path(folder).rglob("*") if path.is_file() and path.suffix in extensions]
    sources += [Path(name) for name in ("pyproject.toml", "requirements-research.txt", "Makefile",
                                       "vercel.json", ".vercelignore")]
    return object_id({path.as_posix(): digest(path) for path in sources})


def build_case(dataset: str | Path, evaluation_dir: str | Path, output: str | Path,
               previous_case: str | Path | None = None, prior_snapshots: Path | None = None,
               *, evaluation_dataset: str | Path | None = None,
               ppo_stress_study: dict | None = None, ppo_stress_exposure: list | None = None,
               ppo_fixed_cash: dict | None = None, live_snapshot: dict | None = None) -> dict:
    """Build a current proposal and tie it to a reproducible, immutable historical comparison."""
    dataset, evaluation_dir, output = Path(dataset), Path(evaluation_dir), Path(output)
    provenance = verify_prepared_dataset(dataset)
    classifier = json.loads((evaluation_dir / "classifier.json").read_text())
    protocol = classifier["protocol"]
    evaluation = json.loads((evaluation_dir / "portfolio-evaluation.json").read_text())
    if evaluation["protocol"] != protocol:
        raise ValueError("Portfolio/classifier protocol mismatch")
    results = json.loads((evaluation_dir / "results.json").read_text())
    if results["evaluation_id"] != evaluation["id"] or results["input_hashes"] != evaluation["input_hashes"]:
        raise ValueError("Historical results do not match the frozen comparison")
    if live_snapshot and live_snapshot["frozen_through"] != results["end"]:
        raise ValueError("Published market reading refers to a different frozen evaluation")
    ppo = evaluation["ppo"]
    if ppo:
        validate_ppo(evaluation_dir, ppo, protocol)

    source_hash = _source_tree_hash()
    method = "research-review-v2"
    evidence_inputs = {filename: digest(evaluation_dir / filename) for filename in
                       ("classifier.json", "portfolio-evaluation.json", "results.json")}
    legacy_path = Path("artifacts/legacy/2026-09-04/run-evidence.json")
    supplemental = {
        key: evidence for key, evidence in {
            "ppo_stress_study": ppo_stress_study, "ppo_stress_exposure": ppo_stress_exposure,
            "ppo_fixed_cash": ppo_fixed_cash, "live_snapshot": live_snapshot,
        }.items() if evidence is not None
    }
    snapshot_id = "case-" + object_id({
        "method": method, "source": source_hash, "provenance": provenance, "evaluation": evidence_inputs,
        "evaluation_directory": str(evaluation_dir), "legacy": digest(legacy_path),
        **{key: object_id(evidence) for key, evidence in supplemental.items()},
    })
    archive = output.parent / "cases" / snapshot_id / "case.json"
    published = prior_snapshots / snapshot_id / "case.json" if prior_snapshots else None
    # Identical inputs reuse the complete previous case. Solver roundoff must
    # not create a new publication or change a previously content-verified case.
    for candidate in (published, archive, previous_case):
        if candidate and Path(candidate).is_file():
            saved = json.loads(Path(candidate).read_text())
            manifest = saved["manifest"]
            if manifest["snapshot_id"] == snapshot_id:
                verify_case_evidence(saved)
                write_json(output / "case.json", saved)
                return saved

    prices = pd.read_csv(dataset / "prices.csv", index_col=0, parse_dates=True)
    features = pd.read_csv(dataset / "features.csv", index_col=0, parse_dates=True)
    if provenance["hashes"] == evaluation["input_hashes"]:
        frozen_prices, frozen_features = prices, features
    else:
        frozen_dataset = Path(evaluation_dataset or dataset)
        if any(digest(frozen_dataset / f"{key}.csv") != evaluation["input_hashes"][key]
               for key in ("prices", "features")):
            raise ValueError("Supplemental evidence requires the frozen evaluation inputs")
        frozen_prices = pd.read_csv(frozen_dataset / "prices.csv", index_col=0, parse_dates=True)
        frozen_features = pd.read_csv(frozen_dataset / "features.csv", index_col=0, parse_dates=True)
    end = str(prices.index[-1].date())
    if live_snapshot and live_snapshot["feature_date"] < end:
        raise ValueError("Published market reading is older than the prepared case")
    benchmarks = evaluation["benchmarks"]
    if evaluation["input_hashes"] == provenance["hashes"] and end == protocol["portfolio_evaluation_end"]:
        cvar = benchmarks["CVaR paper mandate"]
    else:
        cvar = run_cvar_portfolio(prices, features, protocol["test_start"], end)

    current = np.asarray(cvar["weights"][-1])
    score = float(features.contagion_risk_score.iloc[-1])
    constraints = mandate(score)
    proposal_result = solve(prices, features, current)
    target_summary = summarize_solution(proposal_result, prices)
    proposal = target_summary.copy()
    proposal.update(
        id="proposal-" + object_id({"inputs": provenance["hashes"], "previous": current.tolist(),
                                   "weights": proposal["weights"]}),
        as_of=end, prior_weights=current.tolist(), kind="Off-cycle indicative research proposal",
        constraints=asdict(constraints), constraint_checks=constraint_diagnostics(
            proposal_result.weights, constraints).to_dict("records"),
        configuration={
            **{key: CVAR_CONFIGURATION[key] for key in (
                "risk_aversion", "cvar_penalty", "contagion_penalty", "turnover_penalty",
                "volatility_penalty", "confidence_level")},
            "graph_strength": CVAR_CONFIGURATION["graph_penalty_strength"],
            "lookback": CVAR_CONFIGURATION["lookback_window"],
        },
    )
    ledger = CloseLedger()
    ledger.values = current * cvar["metrics"]["ending_value"]
    preview = ledger.advance(np.zeros(len(ASSETS)), proposal["weights"])
    proposal["preview"] = {
        "cost": preview["transaction_costs"], "post_cost_weights": preview["weights"].tolist(),
        "notionals": dict(zip(ASSETS, preview["trades"].tolist(), strict=True)),
        "assumption": "Current marks held fixed for illustration; actual next-close execution will differ.",
    }
    diagnostics = [{"name": "Current graph treatment", **target_summary}]
    for name, changes in [
        ("Covariance uplift off", {"graph_penalty_strength": 0.}),
        ("Node penalty off", {"contagion_penalty": 0.}),
        ("Both graph treatments off", {"graph_penalty_strength": 0., "contagion_penalty": 0.}),
    ]:
        diagnostics.append({"name": name, **summarize_solution(solve(prices, features, current, **changes), prices)})
    sensitivities = []
    for risk in (1, 2, 4, 6, 8, 10, 14, 18):
        solution = proposal_result if risk == CVAR_CONFIGURATION["risk_aversion"] else solve(
            prices, features, current, risk_aversion=risk)
        sensitivities.append({"risk_aversion": risk, **summarize_solution(solution, prices)})
    alternative = optimize_cvar_portfolio(
        prices, features, lookback_window=126, risk_aversion=7, cvar_penalty=9,
        contagion_penalty=.9, graph_penalty_strength=.4,
        constraints=PortfolioConstraints(max_single_name_weight=.2, max_bank_exposure=.7,
                                         min_cash_weight=.05, max_cash_weight=.6),
    )
    components, coverage = score_evidence(features)
    guidance = editorial(score)
    corr = prices[BANKS].pct_change(fill_method=None).tail(RISK_CORRELATION_LOOKBACK).corr()
    review = review_status(
        provenance["status"] == "downloaded_verified", proposal["diagnostics"].get("status") == "optimal",
        all(row["Status"] == "Pass" for row in proposal["constraint_checks"]), proposal["weights"][-1], guidance,
    )
    case = {
        "results": results,
        "reward_diagnostic": _reward_diagnostic(prices, cvar, score),
        "provenance": provenance,
        "score": score,
        "score_record": score_record(features.loc[coverage == len(COMPONENTS), "contagion_risk_score"]),
        "stress_outcomes": stress_outcomes(frozen_features.contagion_risk_score,
                                           frozen_features[[column for _, column, _, _ in COMPONENTS]].notna().all(axis=1),
                                           classifier),
        "zeb_reference": zeb_reference(frozen_prices, frozen_features, results),
        "regime": regime_label(score),
        "score_percentile": float(features.contagion_risk_score.rank(pct=True).iloc[-1] * 100),
        "components": components,
        "component_coverage": {"current": int(coverage.iloc[-1]),
                               "incomplete_history_rows": int((coverage < len(COMPONENTS)).sum())},
        "history": [{"date": str(date.date()), "score": float(value), "components": int(coverage.loc[date])}
                    for date, value in features.contagion_risk_score.tail(SCORE_HISTORY_LENGTH).items()],
        "correlation": corr.to_dict(),
        "correlation_lookback": RISK_CORRELATION_LOOKBACK,
        "mean_correlation": float(corr.to_numpy()[~np.eye(len(BANKS), dtype=bool)].mean()),
        "node_stress": bank_node_stress(features, BANKS).to_dict(),
        "proposal": proposal,
        "allocation_rows": allocation_rows(current, proposal["weights"]),
        "review": review,
        "guidance": guidance,
        "scenarios": scenario_evidence(prices),
        "classifier": classifier,
        "ppo": ppo,
        "benchmarks": benchmarks,
        "legacy": json.loads(legacy_path.read_text()),
        "alternative": summarize_solution(alternative, prices),
        "diagnostics": diagnostics,
        "sensitivities": sensitivities,
        "evaluation_directory": str(evaluation_dir),
        "evaluation_id": evaluation["id"],
        "evaluation_input_hashes": evaluation["input_hashes"],
        "static_weights": evaluation["static_weights"],
        "static_fixed_on": evaluation["static_fixed_on"],
        "paper_run": cvar,
        "actual_weights": current.tolist(),
        "last_scheduled_target": cvar["targets"][-1],
        "macro": {column: float(features[column].iloc[-1]) for column in ("ca_2y", "ca_10y", "policy_rate")},
        "execution": {"cost_bps": ledger.cost_rate * 10_000, "trade_threshold": ledger.threshold},
    }

    case.update(supplemental)
    evidence_hash = object_id(case)
    case["manifest"] = {
        "schema_version": 1, "snapshot_id": snapshot_id, "generated_at": utcnow(), "feature_date": end,
        **({"market_date": live_snapshot["feature_date"]} if live_snapshot else {}),
        "source_status": provenance["status"], "case_url": f"/snapshots/{snapshot_id}/",
        "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_tree_hash": source_hash, "method": method, "evidence_hash": evidence_hash,
        "source_observation_dates": {key: provenance[key]["quality"]["last_observation"]
                                     for key in ("market", "macro")},
        "feature_sha256": provenance["hashes"]["features"], "model_id": ppo["id"] if ppo else None,
        "classifier_id": classifier["id"],
    }
    write_json(archive, case, immutable=True)
    write_json(output / "case.json", case)
    return case
