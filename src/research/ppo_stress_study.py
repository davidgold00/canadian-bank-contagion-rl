"""Frozen inputs, PPO development and next-close ledgers for the score ablation."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import gzip
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import pandas as pd

from src.features.macro_features import make_macro_features
from src.features.market_features import make_market_features
from src.features.stress_features import make_contagion_risk_score
from src.rl.env import CanadianBankContagionEnv
from src.rl.reward import portfolio_reward

from .execution import CloseLedger, ObservationSpec, constrained_ppo, simulate
from .provenance import ASSETS, TRADABLES, digest, object_id, validate_panel, write_json
from .training import ppo_policy

EXPERIMENT = Path("experiments/ppo-stress-observation-v1")
SCORE = "contagion_risk_score"
SLOT = "stress_score_slot"
PPO_ARMS = ("ppo_zero", "ppo_score")
REFERENCES = ("stress_rule", "equal_weight")
SOURCES = (
    "scripts/run_ppo_stress_study.py",
    "src/research/ppo_stress_study.py",
    "src/research/training.py",
    "src/research/execution.py",
    "src/research/provenance.py",
    "src/rl/env.py",
    "src/rl/reward.py",
    "src/features/market_features.py",
    "src/features/macro_features.py",
    "src/features/stress_features.py",
)


def load_protocol():
    return json.loads((EXPERIMENT / "protocol.json").read_text())


def asof_panel(market, macro):
    """Build features on complete TSX sessions with conservative source cutoffs."""
    delayed = ["CADUSD=X", "CL=F", "^VIX"]
    macro_columns = ["policy_rate", "ca_2y", "ca_5y", "ca_10y"]
    validate_panel(market, TRADABLES, positive=True)
    validate_panel(market, delayed)
    validate_panel(macro, macro_columns)
    prices = market[TRADABLES].dropna()
    public_prices = market[delayed].ffill().reindex(prices.index, method="ffill").shift(1)
    model_prices = pd.concat([prices, public_prices], axis=1)
    features = make_market_features(model_prices)

    macro = macro[macro_columns].assign(
        slope_10y_2y=macro.ca_10y - macro.ca_2y,
        curvature=2 * macro.ca_5y - macro.ca_2y - macro.ca_10y,
    )
    aligned = make_macro_features(macro).reindex(prices.index, method="ffill").shift(1)
    features = features.join(aligned)
    features[SCORE] = make_contagion_risk_score(features)
    return prices, features


def policy_features(features, spec, use_score):
    # The last column is also supplied to the reward in both arms.
    return features[list(spec.features[:-1])].assign(
        **{SLOT: features[SCORE] / 100 if use_score else 0.0, SCORE: features[SCORE]}
    )


def make_spec(protocol):
    published = json.loads(Path(protocol["published_observation_schema"]).read_text())
    return ObservationSpec(
        tuple(published["assets"]), (*published["features"], SLOT), published["lookback"]
    )


def equal_policy(history, feature_history, holdings):
    return constrained_ppo(np.zeros(len(ASSETS)))


def rule_policy(threshold, multiplier):
    full = equal_policy(None, None, None)
    reduced = full * multiplier
    reduced[ASSETS.index("cash")] += 1 - multiplier

    def decide(history, feature_history, holdings):
        return reduced if feature_history[SCORE].iloc[-1] >= threshold else full

    return decide


def tail_mean(returns, fraction):
    """Negative mean of the worst ceil(fraction * n) returns on the last axis."""
    count = int(np.ceil(fraction * returns.shape[-1]))
    return -np.partition(returns, count - 1, axis=-1)[..., :count].mean(axis=-1)


def annual_net(returns, sessions):
    return np.expm1(np.log1p(returns).mean(axis=-1) * sessions)


def segment(prices, features, start, end, policy, protocol):
    return simulate(
        prices, features, start, end, policy,
        frequency=protocol["decision_frequency_sessions"], capital=protocol["capital_cad"],
    )


def tune_rule(prices, features, fold, protocol):
    def metrics(policy):
        ledger = segment(
            prices, features, fold["validation_start"], fold["validation_end"], policy, protocol
        )["ledger"]
        returns = np.array([row["daily_return"] for row in ledger[1:]])
        return {
            "daily_es": float(tail_mean(returns, protocol["expected_shortfall_tail"])),
            "annual_net": float(annual_net(returns, protocol["annual_sessions"])),
        }

    reference = metrics(equal_policy)
    candidates = []
    for threshold, multiplier in product(
        protocol["rule_thresholds"], protocol["rule_exposure_multipliers"]
    ):
        result = metrics(rule_policy(threshold, multiplier))
        candidates.append({
            "threshold": threshold, "multiplier": multiplier, **result,
            "qualifies": result["annual_net"] - reference["annual_net"]
            >= -protocol["maximum_annual_return_cost"],
        })
    eligible = [candidate for candidate in candidates if candidate["qualifies"]]

    def selection_key(candidate):
        return (
            0 if eligible else -candidate["annual_net"], candidate["daily_es"],
            -candidate["threshold"], -candidate["multiplier"],
        )

    return {
        "equal_weight": reference, "candidates": candidates,
        "selected": min(eligible or candidates, key=selection_key),
    }


def validation_reward(run, prices, features):
    returns = prices.pct_change(fill_method=None).fillna(0).assign(cash=0)
    rewards = []
    for row in run["ledger"][1:]:
        date = pd.Timestamp(row["date"])
        risk = features.at[date, SCORE]
        daily = row["daily_return"]
        rewards.append(portfolio_reward(
            daily, vol=returns.loc[date].std(ddof=0) * np.sqrt(252),
            drawdown=row["drawdown"], turnover=row["turnover"], contagion=risk, stress=risk,
            excess=daily - returns.at[date, "XFN.TO"],
        ))
    return float(np.mean(rewards))


def develop_job(job):
    output, fold, arm, seed = job
    prices, features, spec, protocol, steps = _worker_inputs
    from stable_baselines3 import PPO
    import torch

    torch.set_num_threads(1)
    path = output / "checkpoints" / fold["id"] / f"{arm}-{seed}.zip"
    record = path.with_suffix(".json")
    if record.exists():
        result = json.loads(record.read_text())
        if digest(path) != result["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed: {path}")
        return result

    inputs = policy_features(features, spec, arm == "ppo_score")
    train = prices.loc[:fold["training_end"]]
    env = CanadianBankContagionEnv(
        train, inputs.loc[train.index], spec=spec, lookback=spec.lookback,
        start_date=fold["training_start"], capital=protocol["capital_cad"],
        transaction_cost_bps=protocol["cost_bps"],
    )
    model = PPO(
        "MlpPolicy", env, seed=seed, device="cpu", n_steps=protocol["rollout_steps"], verbose=0,
    )
    model.learn(total_timesteps=steps)
    if model.num_timesteps != steps:
        raise ValueError("PPO budget must be a whole number of rollouts")
    policy = ppo_policy(model, spec, prices, inputs)
    validation = segment(
        prices, inputs, fold["validation_start"], fold["validation_end"], policy, protocol
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.zip")
    model.save(temp)
    temp.replace(path)
    result = {
        "fold": fold["id"], "policy": arm, "seed": seed,
        "checkpoint": str(path.relative_to(output)), "checkpoint_sha256": digest(path),
        "validation_reward": validation_reward(validation, prices, features),
        "completed_steps": model.num_timesteps,
    }
    write_json(record, result, immutable=True)
    print(f"Development complete: {fold['id']} {arm} seed {seed}", flush=True)
    return result


def ledger_path(output, fold, policy, seed=None):
    suffix = "" if seed is None else f"-{seed}"
    return output / "ledgers" / fold / f"{policy}{suffix}.json.gz"


def save_ledger(path, run, features):
    dates = [target["decision_date"] for target in run["targets"]]
    run["decision_scores"] = features.loc[pd.to_datetime(dates), SCORE].tolist()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    payload = json.dumps(run, separators=(",", ":"), allow_nan=False).encode()
    temp.write_bytes(gzip.compress(payload, compresslevel=6, mtime=0))
    temp.replace(path)


def evaluate_job(job):
    output, fold, arm, seed, developed = job
    prices, features, spec, protocol, _ = _worker_inputs
    from stable_baselines3 import PPO

    path = ledger_path(output, fold["id"], arm, seed)
    if path.exists():
        return
    model = PPO.load(output / developed["checkpoint"], device="cpu")
    inputs = policy_features(features, spec, arm == "ppo_score")
    policy = ppo_policy(model, spec, prices, inputs)
    run = segment(prices, inputs, fold["evaluation_start"], fold["evaluation_end"], policy, protocol)
    run["policy"] = arm
    run["seed"] = seed
    run["checkpoint_sha256"] = developed["checkpoint_sha256"]
    save_ledger(path, run, features)


def initialize_worker(prices, features, spec, protocol, steps):
    global _worker_inputs
    _worker_inputs = prices, features, spec, protocol, steps


def realized_folds(prices, protocol, declarations):
    def dates(start, end):
        selected = prices.index[(prices.index >= pd.Timestamp(start)) & (prices.index < end)]
        return str(selected[0].date()), str(selected[-1].date())

    return [
        {
            "id": fold["id"],
            **dict(zip(("training_start", "training_end"), dates(
                protocol["train_start"], pd.Timestamp(fold["validation_start"])
            ))),
            **dict(zip(("validation_start", "validation_end"), dates(
                fold["validation_start"], pd.Timestamp(fold["evaluation_start"])
            ))),
            **dict(zip(("evaluation_start", "evaluation_end"), dates(
                fold["evaluation_start"], pd.Timestamp(fold["evaluation_end"]) + pd.Timedelta(days=1)
            ))),
        }
        for fold in declarations
    ]


def collect(output, protocol, workers, integration):
    intake = Path(protocol["intake"])
    for name, expected in protocol["sha256"].items():
        if digest(intake / name) != expected:
            raise ValueError(f"Frozen input changed: {name}")
    schema = protocol["published_observation_schema"]
    spec = make_spec(protocol)
    prices, features = asof_panel(
        pd.read_csv(intake / "market.csv", index_col=0, parse_dates=True),
        pd.read_csv(intake / "macro.csv", index_col=0, parse_dates=True),
    )
    smoke = protocol["integration"]
    folds = realized_folds(prices, protocol, [
        fold for fold in protocol["folds"] if not integration or fold["id"] == smoke["fold"]
    ])
    seeds = [smoke["seed"]] if integration else protocol["seeds"]
    steps = smoke["training_steps"] if integration else protocol["training_steps"]
    ledger = CloseLedger()
    if (ledger.threshold != protocol["trade_threshold"]
            or ledger.cost_rate != protocol["cost_bps"] / 10000
            or protocol["decision_frequency_sessions"] != 1):
        raise ValueError("Frozen execution settings differ from the shared daily ledger")

    identity = json.loads(json.dumps({
        "protocol_sha256": digest(EXPERIMENT / "protocol.json"),
        "protocol_text_sha256": digest(EXPERIMENT / "protocol.md"),
        "schema_sha256": digest(schema), "schema": asdict(spec),
        "source_sha256": {name: digest(name) for name in SOURCES},
        "input_sha256": protocol["sha256"], "folds": folds, "seeds": seeds,
        "steps": steps, "rollout_steps": protocol["rollout_steps"], "integration": integration,
        "execution": {"method": "next-close-v2", "capital_cad": protocol["capital_cad"],
                      "cost_bps": protocol["cost_bps"], "threshold": protocol["trade_threshold"],
                      "frequency": protocol["decision_frequency_sessions"], "assets": ASSETS},
        "training": {"algorithm": "PPO", "policy": "MlpPolicy", "device": "cpu", "threads": 1,
                     "other_settings": "Stable Baselines3 defaults", "checkpoint": "fixed terminal",
                     "reward": "unchanged portfolio_reward defaults; same realized score in both arms"},
        "runtime": {"python": platform.python_version(), "machine": platform.machine(), **{
            pkg: version(pkg) for pkg in ("numpy", "pandas", "scipy", "torch", "gymnasium", "stable-baselines3")
        }},
    }))
    manifest = output / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text())["identity"] != identity:
            raise ValueError("Run identity changed. Use a new output directory.")
    else:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=False, capture_output=True, text=True
        ).stdout.strip() or None
        write_json(manifest, {"id": object_id(identity), "source_commit": revision, "identity": identity})

    rules = {fold["id"]: tune_rule(prices, features, fold, protocol) for fold in folds}
    with ProcessPoolExecutor(
        max_workers=workers, initializer=initialize_worker,
        initargs=(prices, features, spec, protocol, steps),
    ) as pool:
        jobs = [
            (output, fold, arm, seed)
            for fold, seed, arm in product(folds, seeds, PPO_ARMS)
        ]
        developed = list(pool.map(develop_job, jobs))
        write_json(output / "development.json", {"rules": rules, "ppo": developed}, immutable=True)
        print("Development frozen. Evaluating fixed policies.", flush=True)
        futures = [
            pool.submit(evaluate_job, (*job, trained))
            for job, trained in zip(jobs, developed, strict=True)
        ]
        for fold in folds:
            selected = rules[fold["id"]]["selected"]
            policies = (
                ("stress_rule", rule_policy(selected["threshold"], selected["multiplier"])),
                ("equal_weight", equal_policy),
            )
            for arm, policy in policies:
                path = ledger_path(output, fold["id"], arm)
                if not path.exists():
                    run = segment(
                        prices, features, fold["evaluation_start"], fold["evaluation_end"], policy, protocol
                    )
                    run["policy"] = arm
                    save_ledger(path, run, features)
        for future in futures:
            future.result()
    print(f"Saved {'integration' if integration else 'study'} ledgers in {output}", flush=True)
