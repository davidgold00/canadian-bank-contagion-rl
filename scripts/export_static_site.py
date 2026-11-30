"""Compatibility entry point for rendering a saved Northern Signal case."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dashboard.case_site import render_case


def write_pages(case_path: str = "artifacts/current/case.json", output: str = "build/current") -> Path:
    """Publish a complete release from the chosen case evidence."""
    return render_case(case_path, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="artifacts/current/case.json")
    parser.add_argument("--output", default="build/current")
    args = parser.parse_args()
    write_pages(args.case, args.output)
