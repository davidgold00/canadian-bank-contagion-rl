"""Build the published website from the saved case using Python's standard library."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dashboard.case_site import render_case


def main() -> None:
    """Retain prior public snapshots when Vercel builds from a fresh Git checkout."""
    if os.environ.get("VERCEL_ENV") == "production" and not Path("build/current").exists():
        from scripts.restore_publication import restore
        restore()
    render_case("artifacts/current/case.json")


if __name__ == "__main__":
    main()
