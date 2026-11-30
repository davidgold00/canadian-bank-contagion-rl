"""Exercise the allocation pipeline on synthetic CSVs without changing verified research."""
import json
import sys
from html import escape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from stable_baselines3 import PPO

from src.features.macro_features import make_macro_features
from src.features.market_features import make_market_features
from src.features.stress_features import make_contagion_risk_score
from src.research.case import BANKS, PRESETS, scenario_network, scenario_paths, solve
from src.research.execution import ObservationSpec, simulate
from src.research.provenance import ASSETS, digest, write_json
from src.research.training import ppo_policy


def main() -> None:
    """Run both policies over the last quarter of sample sessions and show their toy ledgers."""
    cfg = json.loads(Path("configs/research-case.json").read_text())
    baseline = Path(cfg["evaluation"]) / "ppo"
    manifest = json.loads((baseline / "manifest.json").read_text())
    chosen = next(r for r in manifest["candidates"] if r["seed"] == manifest["selected_seed"])
    checkpoint = baseline / chosen["artifact"]
    if digest(checkpoint) != chosen["sha256"]:
        raise ValueError("Sample inference checkpoint differs from the verified model")
    sample = Path("data/sample")
    prices = pd.read_csv(sample / "market_prices.csv", index_col=0, parse_dates=True)
    macro = pd.read_csv(sample / "macro.csv", index_col=0, parse_dates=True)
    features = make_market_features(prices).join(make_macro_features(macro).reindex(prices.index, method="ffill").shift(1))
    features["contagion_risk_score"] = make_contagion_risk_score(features)
    spec = ObservationSpec(**manifest["schema"])
    # Synthetic CSV columns are ordered differently. Select by the trained feature names.
    ordered = features.loc[:, list(spec.features)]
    model = PPO.load(checkpoint, device="cpu")
    start, end = prices.index[len(prices) * 3 // 4], prices.index[-1]
    ppo = simulate(prices, features, start, end, ppo_policy(model, spec, prices, ordered))
    cvar = simulate(prices, features, start, end,
                    lambda p, f, w: solve(p, f, w).weights.reindex(ASSETS).to_numpy(), frequency=10)
    network = scenario_network(prices)
    result = {"kind": "Model-derived synthetic demonstration", "start": cvar["start"], "end": cvar["end"],
              "inputs": {f: digest(sample / f) for f in ("market_prices.csv", "macro.csv")},
              "score": float(features.contagion_risk_score.iloc[-1]), "banks": BANKS, "network": network.tolist(),
              "liquidity_scenario": scenario_paths(network, PRESETS["Liquidity squeeze"]),
              "seed": chosen["seed"], "checkpoint_sha256": chosen["sha256"], "CVaR portfolio": cvar, "PPO agent": ppo}
    destination = Path("build/sample")
    write_json(destination / "sample.json", result)
    rows = "".join(f"<tr><th>{name}</th><td>{result[name]['metrics']['ending_value']:,.0f}</td>"
                   f"<td>{result[name]['metrics']['max_drawdown']:.1%}</td></tr>"
                   for name in ("CVaR portfolio", "PPO agent"))
    html = (f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>Synthetic demonstration | Northern Signal</title>'
            f'<main><h1>Synthetic demonstration</h1><p>The two simulated paper portfolios ran on synthetic data '
            f'from {escape(result["start"])} to {escape(result["end"])}. PPO used the saved checkpoint for seed '
            f'{chosen["seed"]}. These outputs illustrate execution only.</p><p>Model-derived contagion risk score '
            f'{result["score"]:.1f} / 100.</p><table><caption>Synthetic portfolio paths</caption><tr><th>Portfolio</th>'
            f'<th>Ending value (CAD)</th><th>Max drawdown</th></tr>{rows}</table><p><a href="sample.json">'
            f'View the synthetic ledgers, network and liquidity scenario</a></p><p>Educational research, '
            f'not investment advice.</p></main></html>')
    (destination / "index.html").write_text(html)
    print(destination / "index.html")


if __name__ == "__main__":
    main()
