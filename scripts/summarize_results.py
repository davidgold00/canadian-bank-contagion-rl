"""Regenerate the canonical historical results from a frozen evaluation."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.research.config import CONFIG_PATH, load_research_config
from src.research.provenance import write_json
from src.research.results import generate_results


def main() -> None:
    """Write results beside their source evaluation, or verify the existing artifact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    config = load_research_config(args.config)
    result = generate_results(config.dataset, config.evaluation)
    path = config.evaluation / "results.json"
    if args.check:
        if result != json.loads(path.read_text()):
            raise SystemExit(f"Historical results differ from {path}")
    else:
        write_json(path, result)
    print(path)


if __name__ == "__main__":
    main()
