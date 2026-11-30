"""Fit the classifier and optionally train the declared PPO seeds on verified inputs."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from src.research.evaluation import evaluate_classifier
from src.research.provenance import verify_prepared_dataset
from src.research.training import train_and_evaluate


def main() -> None:
    """Capture one versioned training run in the requested evaluation directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ppo", action="store_true")
    parser.add_argument("--steps", type=int, default=100000)
    args = parser.parse_args()
    provenance = verify_prepared_dataset(args.dataset)
    if provenance["status"] != "downloaded_verified":
        raise ValueError("Verified data required for current research training")
    result_hash = provenance["hashes"]["features"]
    features = pd.read_csv(args.dataset / "features.csv", index_col=0, parse_dates=True)
    result = evaluate_classifier(features, result_hash, args.output / "classifier.json")
    selected = result["selected_model"]
    print(f"{selected} · {result['id']}", flush=True)
    if args.ppo:
        prices = pd.read_csv(args.dataset / "prices.csv", index_col=0, parse_dates=True)
        train_and_evaluate(prices, features, result["protocol"], result_hash,
                           args.output / "ppo", steps=args.steps)


if __name__ == "__main__":
    main()
