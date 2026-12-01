"""Validation-only cash matching and paired evaluation of the saved stress rule."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .execution import CloseLedger
from .ppo_stress_results import (
    PRIMARY, bootstrap, format_effect, metrics, read_evidence, read_ledger, verdict,
)
from .ppo_stress_study import (
    EXPERIMENT as PARENT, asof_panel, equal_policy, ledger_path, load_protocol,
    realized_folds, rule_policy, save_ledger, segment,
)
from .provenance import ASSETS, digest, object_id, write_json

EXPERIMENT = Path("experiments/ppo-fixed-cash-v1")
POLICIES = ("stress_rule", "fixed_cash", "equal_weight")
LABELS = {"stress_rule": "Stress rule", "fixed_cash": "Fixed cash",
          "equal_weight": "Feasible equal weight"}
CASH = ASSETS.index("cash")
SOURCES = (
    "scripts/run_ppo_fixed_cash.py", "src/research/ppo_fixed_cash.py",
    "src/research/ppo_stress_results.py", "src/research/ppo_stress_study.py",
    "src/research/execution.py", "src/research/provenance.py",
    "src/features/market_features.py", "src/features/macro_features.py",
    "src/features/stress_features.py",
)


def fixed_policy(cash):
    base = equal_policy(None, None, None)
    target = base * ((1 - cash) / (1 - base[CASH]))
    target[CASH] = cash

    def decide(history, features, holdings):
        return target

    return decide


def held_exposure(run):
    return float((1 - np.asarray(run["weights"])[:-1, CASH]).mean())


def constant_exposure(returns, target, capital):
    """Use the same fills as simulate, omitting trade records during the grid search."""
    ledger = CloseLedger(capital=capital)
    held = []
    for daily in returns:
        held.append(1 - ledger.weights[CASH])
        ledger.advance(daily, target)
    return float(np.mean(held))


def validation_match(prices, features, fold, selected, parent, protocol):
    start, end = fold["validation_start"], fold["validation_end"]
    prices, features = prices.loc[:end], features.loc[:end]
    rule = rule_policy(selected["threshold"], selected["multiplier"])
    rule_run = segment(prices, features, start, end, rule, parent)
    rule_exposure = held_exposure(rule_run)
    returns = (prices.loc[start:end].pct_change(fill_method=None)
               .iloc[1:].assign(cash=0)[ASSETS].to_numpy())
    base_cash = float(equal_policy(None, None, None)[CASH])
    upper_cash = 1 - (1 - base_cash) * selected["multiplier"]
    step = protocol["cash_grid_step"]
    targets = [*np.arange(base_cash, upper_cash, step), upper_cash]
    exposures = [
        constant_exposure(returns, fixed_policy(cash)(None, None, None), parent["capital_cad"])
        for cash in targets
    ]
    gaps = np.abs(np.asarray(exposures) - rule_exposure)
    matched = np.flatnonzero(gaps <= gaps.min() + protocol["exposure_gap_tie_tolerance"])[0]
    cash = float(targets[matched])
    fixed_run = segment(prices, features, start, end, fixed_policy(cash), parent)
    fixed_exposure = held_exposure(fixed_run)
    if not np.isclose(fixed_exposure, exposures[matched], atol=1e-12, rtol=0):
        raise ValueError("Validation search and recorded ledger disagree")
    return {
        "start": start, "end": end, "intervals": len(returns),
        "rule_threshold": selected["threshold"], "rule_multiplier": selected["multiplier"],
        "fixed_cash_target": cash, "rule_held": rule_exposure, "fixed_cash_held": fixed_exposure,
        "held_gap": rule_exposure - fixed_exposure, "candidates": len(targets),
        "cash_grid": {"min": base_cash, "max": upper_cash, "step": step},
    }, {"stress_rule": rule_run, "fixed_cash": fixed_run}


def check_replay(saved, replay, features):
    """Allow floating-point roundoff across platforms while checking the actual fills."""
    numeric = {"weights", "decision_scores", "ledger", "targets", "trades"}
    dates = [target["decision_date"] for target in replay["targets"]]
    replay["decision_scores"] = features.loc[pd.to_datetime(dates), "contagion_risk_score"].tolist()

    def equal(left, right):
        if isinstance(right, dict):
            return left.keys() == right.keys() and all(equal(left[k], value) for k, value in right.items())
        if isinstance(right, list):
            return len(left) == len(right) and all(equal(a, b) for a, b in zip(left, right))
        if isinstance(right, float):
            return np.isclose(left, right, atol=1e-10, rtol=1e-10)
        return left == right

    if not all(equal(saved[key], replay[key]) for key in numeric):
        raise ValueError(f"Replayed ledger differs on {replay['start']} to {replay['end']}")


def render_report(rows, effects, validation, scope, parent):
    block = str(parent["bootstrap"]["block_sessions"][0])
    lines = [
        "# Does the stress rule beat validation-matched fixed cash?", "",
        "Each cash target was selected on the preceding validation year and frozen for the next "
        "two-year evaluation. The fixed portfolio uses the same relative risky weights as the "
        "stress rule. The signed exposure gap is rule minus fixed cash.", "",
        "| Fold | Fixed cash target | Rule validation exposure | Fixed validation exposure | Gap (bp) | "
        "Rule evaluation exposure | Fixed evaluation exposure | Gap (pp) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    lookup = {(row["fold"], row["policy"]): row for row in rows}
    for fold, match in validation.items():
        rule = lookup[fold, "stress_rule"]["average_risky_exposure"]
        fixed = lookup[fold, "fixed_cash"]["average_risky_exposure"]
        lines.append(f"| {fold} | {match['fixed_cash_target']:.4%} | {match['rule_held']:.4%} | "
                     f"{match['fixed_cash_held']:.4%} | {match['held_gap'] * 10000:+.3f} | "
                     f"{rule:.2%} | {fixed:.2%} | {(rule - fixed) * 100:+.2f} |")
    lines += [
        "", "## Paired effects", "",
        "| Fold | Comparison | Δ daily ES (bp) | Δ annualized net return (pp) |",
        "| --- | --- | ---: | ---: |",
    ]
    for comparison in effects:
        name = f"{LABELS[comparison['policy']]} vs {LABELS[comparison['reference']]}"
        for fold, effect in comparison["scopes"].items():
            lines.append(f"| {fold.replace('all_folds', 'All periods')} | {name} | "
                         f"{format_effect(effect['daily_es'], block, 10000)} | "
                         f"{format_effect(effect['annual_net'], block, 100)} |")
    gate = effects[0]["verdict"]
    point = "meet" if gate["point_estimates_pass"] else "miss"
    lines += [
        "", f"Against fixed cash, the average point estimates {point} the joint 10 bp tail-loss "
        "and 2 pp return criteria. The interval verdict is **" + gate["evidence"] + "**.",
        "", "Brackets show separate paired 95% intervals. Bootstrap draws resample historical "
        "dates within folds and hold the fitted policies and cash targets fixed.",
        "", "## Realized exposure, turnover and returns", "",
        "| Fold | Portfolio | Held risk | Daily turnover | Daily ES | Annualized net return |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(f"| {row['fold']} | {LABELS[row['policy']]} | {row['average_risky_exposure']:.2%} | "
                     f"{row['average_daily_turnover']:.2%} | {row['daily_es']:.2%} | {row['annual_net']:.2%} |")
    lines += [
        "", "The comparison controls the risky sleeve and matches exposure during validation. "
        "On the evaluation dates, differences can reflect timing, realized exposure drift and "
        "trading costs. Inference is conditional on these retrospective paths and fixed policies.",
        "", f"Evidence identity: `{scope}`.",
        "", "See [the protocol](../protocol.md), [validation targets](validation.json), "
        "[exact results](results.csv), [paired effects and block sensitivities](summary.json) "
        "and [provenance](manifest.json).",
        "", "Regenerate from the frozen inputs and ledgers:", "", "```sh",
        ".venv/bin/python scripts/run_ppo_fixed_cash.py --output build/ppo-fixed-cash-v1",
        "```", "", "Verify the published run:", "", "```sh",
        ".venv/bin/python scripts/run_ppo_fixed_cash.py --verify experiments/ppo-fixed-cash-v1/run",
        "```", "",
    ]
    return "\n".join(lines)


def run(output, verify=False):
    import gzip

    protocol = json.loads((EXPERIMENT / "protocol.json").read_text())
    parent = load_protocol()
    parent_run = PARENT / "run"
    prior = json.loads((parent_run / "manifest.json").read_text())
    development = json.loads((parent_run / "development.json").read_text())
    parent_evidence = json.loads((parent_run / "summary.json").read_text())["provenance"]
    _, _, _, _, verified_parent = read_evidence(parent_run, parent)
    if parent_evidence != verified_parent:
        raise ValueError("The parent PPO evaluation evidence has changed")

    intake = Path(parent["intake"])
    if any(digest(intake / name) != sha for name, sha in parent["sha256"].items()):
        raise ValueError("Frozen intake has changed")
    prices, features = asof_panel(*(pd.read_csv(intake / name, index_col=0, parse_dates=True)
                                    for name in ("market.csv", "macro.csv")))
    identity = prior["identity"]
    folds = realized_folds(prices, parent, parent["folds"])
    ledger = CloseLedger()
    if (folds != identity["folds"] or ledger.cost_rate != parent["cost_bps"] / 10000
            or ledger.threshold != parent["trade_threshold"] or parent["decision_frequency_sessions"] != 1):
        raise ValueError("Parent folds or execution settings have changed")

    def record_ledger(path, policy, replay):
        if verify:
            with gzip.open(path, "rt") as stream:
                saved = json.load(stream)
            check_replay(saved, replay, features)
        else:
            replay["policy"] = policy
            save_ledger(path, replay, features)
        return str(path.relative_to(output)), digest(path)

    def save(name, value):
        path = output / name
        if verify:
            if json.loads(path.read_text()) != value:
                raise ValueError(f"Regenerated {name} differs from the saved evidence")
        else:
            write_json(path, value, immutable=True)

    matches, ledger_hashes = {}, {}
    for fold in folds:
        fold_id = fold["id"]
        selected = development["rules"][fold_id]["selected"]
        match, replays = validation_match(prices, features, fold, selected, parent, protocol)
        for policy, replay in replays.items():
            path = output / "validation-ledgers" / fold_id / f"{policy}.json.gz"
            name, sha = record_ledger(path, policy, replay)
            ledger_hashes[name] = sha
        if verify:
            recorded = json.loads((output / "validation.json").read_text())[fold_id]
            for key in ("rule_held", "fixed_cash_held", "held_gap"):
                if not np.isclose(match[key], recorded[key], atol=1e-12, rtol=0):
                    raise ValueError(f"Validation exposure does not reproduce for {fold_id}")
                match[key] = recorded[key]
        matches[fold_id] = match
        print(f"{fold_id}: validation cash {match['fixed_cash_target']:.4%}, "
              f"residual {match['held_gap'] * 10000:+.3f} bp", flush=True)
    save("validation.json", matches)

    rows, panels = [], {}
    for fold in folds:
        fold_id = fold["id"]
        policy = fixed_policy(matches[fold_id]["fixed_cash_target"])
        replay = segment(prices, features, fold["evaluation_start"], fold["evaluation_end"], policy, parent)
        path = ledger_path(output, fold_id, "fixed_cash")
        name, sha = record_ledger(path, "fixed_cash", replay)
        ledger_hashes[name] = sha
        returns = []
        reference = read_ledger(ledger_path(parent_run, fold_id, "stress_rule"), "stress_rule",
                                None, fold, identity)
        for arm in POLICIES:
            data = reference if arm == "stress_rule" else read_ledger(
                ledger_path(output if arm == "fixed_cash" else parent_run, fold_id, arm),
                arm, None, fold, identity,
            )
            if data["dates"] != reference["dates"] or not np.array_equal(data["scores"], reference["scores"]):
                raise ValueError(f"Unpaired dates or decision scores for {fold_id}/{arm}")
            rows.append({"fold": fold_id, "policy": arm, **metrics(data, parent)})
            returns.append(data["returns"])
        panels[fold_id] = np.stack(returns)

    pairs = [protocol["primary_comparison"], *protocol["context_comparisons"]]
    positions = [([POLICIES.index(first)], [POLICIES.index(second)]) for first, second in pairs]
    blocks = parent["bootstrap"]["block_sessions"]
    intervals = {block: bootstrap(panels, positions, parent, block) for block in blocks}
    lookup = {(row["fold"], row["policy"]): row for row in rows}
    effects = []
    for i, (first, second) in enumerate(pairs):
        scopes = {}
        for fold in [*panels, "all_folds"]:
            scopes[fold] = {}
            for j, metric in enumerate(PRIMARY):
                estimate = np.mean([lookup[period, first][metric] - lookup[period, second][metric]
                                    for period in (panels if fold == "all_folds" else [fold])])
                scopes[fold][metric] = {
                    "estimate": float(estimate),
                    "intervals": {str(block): intervals[block][fold][i, j].tolist() for block in blocks},
                }
        effects.append({"policy": first, "reference": second, "scopes": scopes,
                        "verdict": verdict(scopes["all_folds"], parent)})

    manifest = {
        "experiment": protocol["experiment"], "parent_evidence": parent_evidence,
        "input_sha256": parent["sha256"], "folds": folds, "execution": identity["execution"],
        "protocol_sha256": {name: digest(EXPERIMENT / name) for name in ("protocol.json", "protocol.md")},
        "source_sha256": {name: digest(name) for name in SOURCES},
        "validation_sha256": digest(output / "validation.json"), "ledger_sha256": ledger_hashes,
    }
    manifest["id"] = object_id(manifest)
    save("manifest.json", manifest)
    save("summary.json", {"id": manifest["id"], "metrics": list(PRIMARY), "comparisons": effects})
    for name, content in {
        "results.csv": pd.DataFrame(rows).to_csv(index=False, lineterminator="\n"),
        "report.md": render_report(rows, effects, matches, manifest["id"], parent),
    }.items():
        path = output / name
        if verify:
            if path.read_text() != content:
                raise ValueError(f"Regenerated {name} differs from the saved evidence")
        else:
            path.write_text(content)
    print(f"{'Verified' if verify else 'Generated'} fixed-cash evidence {manifest['id']} in {output}")
