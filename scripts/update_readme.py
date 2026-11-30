"""Regenerate just the results section of the README from the configured evaluation."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dashboard.results_view import markdown_results
from src.research.config import load_research_config


def update(check: bool = False) -> None:
    """Preserve all prose outside the generated section and detect stale findings in CI."""
    config = load_research_config()
    results = json.loads((config.evaluation / "results.json").read_text())
    path = Path("README.md")
    original = path.read_text()
    before, start, rest = original.partition("<!-- results:start -->")
    _, end, after = rest.partition("<!-- results:end -->")
    if not start or not end:
        raise ValueError("README is missing results markers")
    content = before + start + "\n" + markdown_results(results) + "\n" + end + after
    if check and content != original:
        raise SystemExit("README results differ from the evaluation. Run python3 scripts/update_readme.py.")
    if not check:
        path.write_text(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    update(parser.parse_args().check)
