"""Regenerate paired effects, block intervals and the report from saved ledgers."""

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .ppo_stress_study import (
    EXPERIMENT, PPO_ARMS, REFERENCES, annual_net, ledger_path, tail_mean,
)
from .provenance import ASSETS, digest, object_id, write_json

POLICIES = (*PPO_ARMS, *REFERENCES)
LABELS = {
    "ppo_zero": "PPO without score",
    "ppo_score": "PPO with score",
    "stress_rule": "Stress rule",
    "equal_weight": "Feasible equal weight",
}
COMPARISONS = (
    ("ppo_score", "ppo_zero"),
    ("ppo_score", "stress_rule"),
    ("ppo_score", "equal_weight"),
    ("ppo_zero", "equal_weight"),
    ("stress_rule", "equal_weight"),
)
PRIMARY = ("daily_es", "annual_net")
BANDS = ("low", "middle", "high")


def read_ledger(path, policy, seed, fold, manifest):
    with gzip.open(path, "rt") as stream:
        run = json.load(stream)
    execution = manifest["execution"]
    if (
        run["method"] != execution["method"] or run["capital"] != execution["capital_cad"]
        or run["frequency"] != execution["frequency"] or run["assets"] != ASSETS
        or run["policy"] != policy or run.get("seed") != seed
        or run["start"] != fold["evaluation_start"] or run["end"] != fold["evaluation_end"]
    ):
        raise ValueError(f"Ledger identity differs from frozen execution: {path}")
    rows = run["ledger"]
    dates = [row["date"] for row in rows]
    nav = np.array([row["portfolio_value"] for row in rows])
    returns = np.array([row["daily_return"] for row in rows[1:]])
    costs = np.array([row["transaction_costs"] for row in rows[1:]])
    turnover = np.array([row["turnover"] for row in rows[1:]])
    if (
        dates != sorted(set(dates)) or dates[0] != run["start"] or dates[-1] != run["end"]
        or nav[0] != run["capital"] or len(run["targets"]) != len(returns)
        or not np.allclose(nav[1:] / nav[:-1] - 1, returns, atol=1e-14, rtol=1e-12)
        or (costs < 0).any() or (turnover < 0).any()
    ):
        raise ValueError(f"Invalid return ledger: {path}")
    weights = np.array(run["weights"])
    targets = np.array([target["weights"] for target in run["targets"]])
    scores = np.array(run["decision_scores"])
    if (
        weights.shape != (len(dates), len(ASSETS)) or targets.shape != weights[1:].shape
        or not np.allclose(weights.sum(axis=1), 1) or not np.allclose(targets.sum(axis=1), 1)
        or (weights < -1e-12).any() or (targets < 0).any()
        or (targets[:, :6] > 0.22 + 1e-12).any() or (targets[:, :7].sum(axis=1) > 0.80 + 1e-12).any()
        or scores.shape != returns.shape or not np.isfinite(scores).all()
        or (scores < 0).any() or (scores > 100).any()
        or any(
            (t["decision_date"], t["execution_date"]) != pair
            for t, pair in zip(run["targets"], zip(dates[:-1], dates[1:], strict=True), strict=True)
        )
    ):
        raise ValueError(f"Invalid decision or holdings ledger: {path}")
    return {
        "dates": dates[1:], "scores": scores, "nav": nav, "returns": returns,
        "costs": costs, "turnover": turnover, "held": 1 - weights[:-1, -1],
        "post_fill": 1 - weights[1:, -1], "target": 1 - targets[:, -1],
        "checkpoint_sha256": run.get("checkpoint_sha256"),
    }


def metrics(data, protocol):
    returns, nav, scores = data["returns"], data["nav"], data["scores"]
    low = scores < protocol["low_stress_score"]
    high = scores >= protocol["high_stress_score"]
    fraction, sessions = protocol["expected_shortfall_tail"], protocol["annual_sessions"]
    result = {
        "intervals": len(returns),
        "daily_es": tail_mean(returns, fraction),
        "annual_net": annual_net(returns, sessions),
        "cumulative_net": nav[-1] / nav[0] - 1,
        "max_drawdown": (nav / np.maximum.accumulate(nav) - 1).min(),
        "average_daily_turnover": data["turnover"].mean(),
        "costs_cad": data["costs"].sum(),
        "average_risky_exposure": data["held"].mean(),
        "high_stress_daily_net": returns[high].mean() if high.any() else None,
        "high_stress_daily_es": tail_mean(returns[high], fraction) if high.sum() >= 20 else None,
    }
    for band, selected in zip(BANDS, (low, ~(low | high), high), strict=True):
        result[f"{band}_intervals"] = int(selected.sum())
        for exposure in ("held", "post_fill", "target"):
            result[f"{band}_{exposure}"] = data[exposure][selected].mean() if selected.any() else None
    return result


def read_evidence(output, protocol):
    manifest = json.loads((output / "manifest.json").read_text())
    identity = manifest["identity"]
    declarations = {fold["id"]: fold for fold in protocol["folds"]}
    if (
        manifest["id"] != object_id(identity) or identity["integration"]
        or identity["protocol_sha256"] != digest(EXPERIMENT / "protocol.json")
        or identity["protocol_text_sha256"] != digest(EXPERIMENT / "protocol.md")
        or identity["input_sha256"] != protocol["sha256"]
        or [f["id"] for f in identity["folds"]] != list(declarations)
        or identity["steps"] != protocol["training_steps"] or identity["seeds"] != protocol["seeds"]
    ):
        raise ValueError("Run does not match the full frozen protocol")
    development = json.loads((output / "development.json").read_text())
    trained = {(row["fold"], row["policy"], row["seed"]): row for row in development["ppo"]}
    keys = [(arm, seed) for arm in PPO_ARMS for seed in protocol["seeds"]]
    keys += [(arm, None) for arm in REFERENCES]
    rows, panels, ledger_hashes = [], {}, {}
    for fold in identity["folds"]:
        fold_id = fold["id"]
        returns = []
        for policy, seed in keys:
            path = ledger_path(output, fold_id, policy, seed)
            data = read_ledger(path, policy, seed, fold, identity)
            if seed is not None:
                checkpoint = trained[fold_id, policy, seed]
                if (
                    checkpoint["completed_steps"] != protocol["training_steps"]
                    or data["checkpoint_sha256"] != checkpoint["checkpoint_sha256"]
                ):
                    raise ValueError(f"Missing or different development checkpoint for {path}")
            if not returns:
                dates, scores = data["dates"], data["scores"]
                declaration = declarations[fold_id]
                if dates[0] < declaration["evaluation_start"] or dates[-1] > declaration["evaluation_end"]:
                    raise ValueError(f"Dates outside the frozen window for {path}")
            if data["dates"] != dates or not np.array_equal(data["scores"], scores):
                raise ValueError(f"Policies do not share the same decision scores and dates: {path}")
            row = {"fold": fold_id, "policy": policy, "seed": seed}
            rows.append({**row, **metrics(data, protocol)})
            returns.append(data["returns"])
            ledger_hashes[str(path.relative_to(output))] = digest(path)
        panels[fold_id] = np.stack(returns)
    if len(trained) != len(identity["folds"]) * len(PPO_ARMS) * len(protocol["seeds"]):
        raise ValueError("Unexpected development coverage")
    identifiers = {
        "id": manifest["id"], "training_manifest_sha256": digest(output / "manifest.json"),
        "analysis_source_sha256": digest(Path(__file__)),
        "development_sha256": digest(output / "development.json"), "ledger_sha256": ledger_hashes,
    }
    return rows, panels, keys, development, identifiers


def pair_indices(keys, seeds):
    def positions(policy):
        return [keys.index((policy, seed)) for seed in (seeds if policy in PPO_ARMS else [None])]

    return [(positions(arm), positions(ref)) for arm, ref in COMPARISONS]


def bootstrap(panels, pairs, protocol, block):
    settings = protocol["bootstrap"]
    rng = np.random.default_rng(settings["seed"])
    draws = settings["draws"]
    fraction, sessions = protocol["expected_shortfall_tail"], protocol["annual_sessions"]
    by_fold = {}
    for fold, panel in panels.items():
        count = panel.shape[1]
        if not 1 <= block <= count:
            raise ValueError("Block does not fit within a fold")
        starts = rng.integers(0, count - block + 1, size=(draws, (count + block - 1) // block))
        sampled = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :count]
        estimates = np.empty((len(pairs), len(PRIMARY), draws))
        for start in range(0, draws, 64):
            batch = slice(start, start + 64)
            aligned = panel[:, sampled[batch]]
            values = np.stack((tail_mean(aligned, fraction), annual_net(aligned, sessions)), axis=1)
            for index, (arm, ref) in enumerate(pairs):
                estimates[index, :, batch] = (values[arm] - values[ref]).mean(axis=0)
        by_fold[fold] = estimates
    by_fold["all_folds"] = np.stack(list(by_fold.values())).mean(axis=0)
    probability = (1 - settings["confidence"]) / 2
    return {
        fold: np.quantile(estimates, (probability, 1 - probability), axis=-1).transpose(1, 2, 0)
        for fold, estimates in by_fold.items()
    }


def effects(rows, policies, panels, protocol):
    seeds = protocol["seeds"]
    pairs = pair_indices(policies, seeds)
    blocks = protocol["bootstrap"]["block_sessions"]
    intervals = {block: bootstrap(panels, pairs, protocol, block) for block in blocks}
    fold_ids = [*panels, "all_folds"]
    lookup = {(row["fold"], row["policy"], row["seed"]): row for row in rows}
    return_rows, comparisons = [], []
    for i, (arm, ref) in enumerate(COMPARISONS):
        values = []
        comparison_seeds = seeds if arm in PPO_ARMS or ref in PPO_ARMS else [None]
        for fold in panels:
            fold_values = []
            for seed in comparison_seeds:
                a = lookup[fold, arm, seed if arm in PPO_ARMS else None]
                b = lookup[fold, ref, seed if ref in PPO_ARMS else None]
                fold_values.append([a[metric] - b[metric] for metric in PRIMARY])
            values.append(fold_values)
        values = np.array(values)
        values = np.concatenate((values, values.mean(axis=0, keepdims=True)))
        for fold, effects_by_seed in zip(fold_ids, values, strict=True):
            for seed, difference in zip(comparison_seeds, effects_by_seed, strict=True):
                return_rows.append({
                    "fold": fold, "policy": arm, "reference": ref, "seed": seed,
                    **dict(zip(PRIMARY, difference.tolist(), strict=True)),
                })
        summary = {"policy": arm, "reference": ref, "scopes": {}}
        for fold, fold_values in zip(fold_ids, values, strict=True):
            summary["scopes"][fold] = {
                metric: {
                    "estimate": float(fold_values[:, j].mean()),
                    "seed_min": float(fold_values[:, j].min()),
                    "seed_max": float(fold_values[:, j].max()),
                    "seed_sd": float(fold_values[:, j].std(ddof=1)) if len(fold_values) > 1 else None,
                    "intervals": {str(block): intervals[block][fold][i, j].tolist() for block in blocks},
                }
                for j, metric in enumerate(PRIMARY)
            }
        comparisons.append(summary)
    return return_rows, comparisons


def verdict(comparison, protocol):
    es = comparison["daily_es"]
    annual = comparison["annual_net"]
    block = str(protocol["bootstrap"]["block_sessions"][0])
    es_gate = -protocol["meaningful_es_reduction"]
    return_gate = -protocol["maximum_annual_return_cost"]
    es_low, es_high = es["intervals"][block]
    return_low, return_high = annual["intervals"][block]
    if es_high <= es_gate and return_low >= return_gate:
        evidence = "supports both gates"
    elif es_low > es_gate:
        evidence = "ES improvement below minimum"
    elif return_high < return_gate:
        evidence = "return cost exceeds limit"
    else:
        evidence = "insufficient precision"
    return {
        "point_estimates_pass": es["estimate"] <= es_gate and annual["estimate"] >= return_gate,
        "evidence": evidence,
    }


def format_effect(outcome, block, factor):
    lo, hi = outcome["intervals"][block]
    return f"{outcome['estimate'] * factor:+.2f} [{lo * factor:+.2f}, {hi * factor:+.2f}]"


def render_report(rows, comparisons, development, protocol):
    primary = str(protocol["bootstrap"]["block_sessions"][0])
    report = [
        "# Does the stress score help PPO?",
        "",
        "This retrospective study used six evaluation years and ten paired PPO seeds per fold. "
        "Both arms kept the published market features, return history and holdings. They differed "
        "only in whether the added input carried the available stress score or zero.",
        "",
        "| Comparison | Δ daily ES (bp) | Δ annualized net return (pp) | Both point estimates pass | Historical evidence |",
        "| --- | ---: | ---: | :---: | --- |",
    ]
    for contrast in comparisons:
        outcome = contrast["scopes"]["all_folds"]
        decision = contrast["verdict"]
        name = f"{LABELS[contrast['policy']]} vs {LABELS[contrast['reference']]}"
        report.append(
            f"| {name} | {format_effect(outcome['daily_es'], primary, 10000)} "
            f"| {format_effect(outcome['annual_net'], primary, 100)} "
            f"| {'Yes' if decision['point_estimates_pass'] else 'No'} | {decision['evidence']} |"
        )
    report.extend([
        "",
        "Brackets give separate 95% paired moving-block intervals using 20-session blocks. "
        "Negative ES differences favor the first policy. The protocol requires at least 10 bp lower "
        "daily ES with at most 2 pp of annualized net return forgone.",
        "",
        "## Folds and seed variation",
        "",
        "| Fold | Comparison | Δ daily ES (bp) | Δ annualized net return (pp) |",
        "| --- | --- | ---: | ---: |",
    ])
    for fold in protocol["folds"]:
        for contrast in comparisons:
            if contrast["reference"] == "equal_weight" and contrast["policy"] == "ppo_zero":
                continue  # All fold comparisons are also in summary.json.
            outcome = contrast["scopes"][fold["id"]]
            name = f"{LABELS[contrast['policy']]} vs {LABELS[contrast['reference']]}"
            report.append(
                f"| {fold['id']} | {name} | {format_effect(outcome['daily_es'], primary, 10000)} "
                f"| {format_effect(outcome['annual_net'], primary, 100)} |"
            )
    score_effect = comparisons[0]["scopes"]["all_folds"]
    es, annual = score_effect["daily_es"], score_effect["annual_net"]
    counts = [row for row in rows if row["policy"] == "equal_weight"]
    sample = ", ".join(
        f"{row['intervals']} intervals in {row['fold']} ({row['high_intervals']} high-stress)"
        for row in counts
    )
    report.extend([
        "",
        f"Across the ten seed pairs, the six-year average score effects ranged from "
        f"{es['seed_min'] * 10000:+.2f} to {es['seed_max'] * 10000:+.2f} bp on ES and "
        f"{annual['seed_min'] * 100:+.2f} to {annual['seed_max'] * 100:+.2f} pp on annualized net return. "
        "The intervals resample shared dates within folds. Seed variation is descriptive.",
        "",
        f"The evaluation covered {sample}.",
        "",
        "## Exposure and trading",
        "",
        "Reported policy averages give each fold equal weight and average all PPO seeds within a fold. "
        "The stress bands use decision-close scores below 50, 50 to below 80, and at least 80.",
        "",
        "| Policy | Mean fold max drawdown | Daily turnover | Costs per fold (CAD) | Risky exposure held | Post-fill risky exposure (low / middle / high) | High-stress daily net / ES (bp) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    frame = pd.DataFrame(rows)
    averages = frame.groupby(["fold", "policy"]).mean(numeric_only=True).groupby("policy").mean()
    for policy in ("ppo_score", "ppo_zero", "stress_rule", "equal_weight"):
        row = averages.loc[policy]
        exposure = " / ".join(f"{row[f'{band}_post_fill']:.1%}" for band in BANDS)
        report.append(
            f"| {LABELS[policy]} | {row.max_drawdown:.2%} | {row.average_daily_turnover:.2%} "
            f"| {row.costs_cad:,.0f} | {row.average_risky_exposure:.1%} | {exposure} "
            f"| {row.high_stress_daily_net * 10000:+.2f} / {row.high_stress_daily_es * 10000:.2f} |"
        )
    choice = ", ".join(
        f"{fold} at score {rule['selected']['threshold']} with {rule['selected']['multiplier']:.0%} of base risky exposure"
        for fold, rule in development["rules"].items()
    )
    report.extend([
        "",
        f"Validation selected the rule for {choice}.",
        "",
        "High-stress net return and ES average the folds with eligible observations. "
        "Target exposure and actual exposure over each return interval are in the results table. "
        "Lower baseline risky exposure can explain part of any tail improvement. "
        "These comparisons do not isolate exposure level from stress timing.",
        "",
        "## Scope and reproduction",
        "",
        "In the published June 2024–September 2026 evaluation, all three PPO seeds trailed feasible "
        "equal weight on return and maximum drawdown. The original PPO could infer stress from market "
        "features and returns. Its observation omitted the composite score. The market-dispersion and "
        "score reward terms applied equally to all allocations on a given day. This study kept those "
        "terms and used the same available score in both training rewards.",
        "",
        "All windows here are retrospective, and the 2024–25 fold overlaps the published test. "
        "Prices were adjusted in the retrospective provider snapshot. The lagged macro data lack "
        "historical release timestamps and vintages. "
        "We reserved no untouched window because the frozen intake ends with the published test. "
        "Inference is conditional on these market paths, fitted policies, feature timing and training budget.",
        "",
        "From the repository root with the pinned research dependencies installed, run",
        "",
        "```sh",
        ".venv/bin/python scripts/run_ppo_stress_study.py",
        "```",
        "",
        "To regenerate and verify the report, tables and bootstrap intervals against the saved ledgers, run",
        "",
        "```sh",
        ".venv/bin/python scripts/run_ppo_stress_study.py --verify experiments/ppo-stress-observation-v1/run",
        "```",
        "",
        "The fold-by-seed results and uncertainty are available as machine-readable "
        "[policy results](results.csv), [paired seed effects](paired-effects.csv) and "
        "[10- and 40-session block sensitivity](summary.json).",
        "",
        "The training metadata record the inputs, checkpoint hashes, completed budgets and validation "
        "choices. The command above also saves model binaries in the local build output. "
        "[Training manifest](manifest.json) · [Development record](development.json)",
        "",
    ])
    return "\n".join(report)


def summarize(output, protocol, verify=False):
    rows, panels, policies, development, identifiers = read_evidence(output, protocol)
    paired, comparisons = effects(rows, policies, panels, protocol)
    for comparison in comparisons:
        comparison["verdict"] = verdict(comparison["scopes"]["all_folds"], protocol)
    summary = {
        "provenance": identifiers, "metrics": list(PRIMARY), "comparisons": comparisons,
        "between_seed_scope": "fixed shared histories; descriptive",
    }
    contents = {
        "results.csv": pd.DataFrame(rows).to_csv(index=False, lineterminator="\n"),
        "paired-effects.csv": pd.DataFrame(paired).to_csv(index=False, lineterminator="\n"),
        "report.md": render_report(rows, comparisons, development, protocol),
    }
    if verify:
        if summary != json.loads((output / "summary.json").read_text()):
            raise ValueError("Saved uncertainty summary differs from evaluation ledgers")
        for name, content in contents.items():
            if (output / name).read_text() != content:
                raise ValueError(f"Saved {name} differs from evaluation ledgers")
        print(f"Verified {len(rows)} policy ledgers, both tables, intervals and report in {output}")
        return
    write_json(output / "summary.json", summary, immutable=True)
    for name, content in contents.items():
        temp = output / f"{name}.tmp"
        temp.write_text(content)
        temp.replace(output / name)
    print(f"Summarized {len(rows)} policy ledgers in {output}")
