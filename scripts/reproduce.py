"""Rebuild a complete independent historical evaluation from verified, offline inputs."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from src.dashboard.case_site import render_case
from src.research.case import build_case, freeze_portfolio_evaluation
from src.research.config import load_research_config
from src.research.evaluation import evaluate_classifier
from src.research.provenance import digest, prepare_dataset, write_json
from src.research.results import generate_results
from src.research.training import train_and_evaluate


def main() -> None:
    """Train all declared seeds and publish a local, isolated reproduction."""
    config = load_research_config()
    reference = config.evaluation
    intake = config.dataset.parent
    root = Path("build/reproductions")
    root.mkdir(parents=True, exist_ok=True)
    job = Path(tempfile.mkdtemp(prefix="run-", dir=root))
    print(f"Independent reproduction: {job}", flush=True)
    dataset, evaluation = job / "dataset", job / "evaluation"
    prepare_dataset(intake / "market.csv", intake / "macro.csv", dataset)
    # Read the serialized dataset with the same parser as the original training CLI.
    prices = pd.read_csv(dataset / "prices.csv", index_col=0, parse_dates=True)
    features = pd.read_csv(dataset / "features.csv", index_col=0, parse_dates=True)
    input_hash = digest(dataset / "features.csv")
    classifier = evaluate_classifier(features, input_hash, evaluation / "classifier.json")
    original = json.loads((reference / "ppo/manifest.json").read_text())
    training = original["identity"]
    train_and_evaluate(prices, features, classifier["protocol"], input_hash, evaluation / "ppo",
                       steps=training["requested_steps"], seeds=training["seeds"])
    freeze_portfolio_evaluation(dataset, evaluation)
    results = generate_results(dataset, evaluation)
    write_json(evaluation / "results.json", results)
    build_case(dataset, evaluation, job / "case")
    render_case(job / "case/case.json", job / "current")
    observed = json.loads((reference / "results.json").read_text())
    print(f"Matched source hashes: {results['input_hashes'] == observed['input_hashes']}. "
          f"Identical result rows: {results['rows'] == observed['rows']}. "
          f"Serve {job / 'current'} to inspect the independent run.")


if __name__ == "__main__":
    main()
