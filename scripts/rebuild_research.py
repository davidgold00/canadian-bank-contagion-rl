"""Rebuild and publish one local case using the verified, frozen comparison."""
import argparse
import fcntl
import json
from pathlib import Path
import sys
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.research.config import CONFIG_PATH, load_research_config
from src.research.provenance import digest, prepare_dataset, utcnow, write_json

PPO_STUDY = Path("experiments/ppo-stress-observation-v1")


def published_ppo_study() -> dict:
    """Read the versioned, verified study evidence for the public case."""
    protocol = PPO_STUDY / "protocol.json"
    manifest = PPO_STUDY / "run/manifest.json"
    run = json.loads(manifest.read_text())
    summary = json.loads((PPO_STUDY / "run/summary.json").read_text())
    if (run["identity"]["integration"] or run["id"] != summary["provenance"]["id"]
            or digest(manifest) != summary["provenance"]["training_manifest_sha256"]
            or digest(protocol) != run["identity"]["protocol_sha256"]):
        raise ValueError("PPO study summary differs from the frozen run")
    return {"protocol": json.loads(protocol.read_text()), "summary": summary}


def check_history(previous: str | Path, current: str | Path) -> None:
    """Require a new evaluation when the current intake revises its historical inputs."""
    import numpy as np
    import pandas as pd
    for name in ("prices", "features", "macro"):
        old = pd.read_csv(Path(previous) / f"{name}.csv", index_col=0, parse_dates=True)
        new = pd.read_csv(Path(current) / f"{name}.csv", index_col=0, parse_dates=True)
        if not old.index.isin(new.index).all() or list(old.columns) != list(new.columns):
            raise ValueError(f"{name}: historical coverage or schema changed. Explicit new evaluation required.")
        if not np.allclose(old.to_numpy(), new.loc[old.index].to_numpy(),
                           rtol=1e-10, atol=1e-12, equal_nan=True):
            raise ValueError(f"{name}: historical vendor/input revisions detected. "
                             "Retain this intake and explicitly evaluate a new input version.")


def rebuild(download: bool = False, config: str | Path = CONFIG_PATH) -> dict:
    """Update the proposal and site while preserving the frozen evaluation period."""
    settings = load_research_config(config)
    job = Path("build/jobs") / (utcnow().replace(":", "-") + "-" + uuid4().hex[:8])
    job.mkdir(parents=True)
    status = {"started": utcnow(), "status": "running", "stages": []}
    trace = job / "status.json"

    def stage(name: str) -> None:
        status["stage"] = name
        status["stages"].append(name)
        write_json(trace, status)
        print(name, flush=True)

    with Path("build/.owner-rebuild.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            pointer = Path("build/current")
            prior_state = Path("build/last-intake.json")
            dataset = settings.dataset
            if download:
                from scripts.download_data import BOC_SERIES, TICKERS
                from src.data.boc_valet import download_boc_series
                from src.data.market_data import download_market_data

                previous = dataset
                if prior_state.exists():
                    previous = Path(json.loads(prior_state.read_text())["dataset"])
                stage("Download verified market observations")
                download_market_data(TICKERS, output=job / "market.csv", fallback=False)
                stage("Download Bank of Canada observations")
                download_boc_series(BOC_SERIES, output=job / "macro.csv", fallback=False)
                stage("Validate completeness, staleness and information alignment")
                dataset = job / "dataset"
                prepare_dataset(job / "market.csv", job / "macro.csv", dataset)
                stage("Detect historical revisions before any new review")
                check_history(previous, dataset)
            else:
                stage("Verify pinned inputs and frozen evaluations")
            from src.research.case import build_case
            stage("Prepare the current paper path and proposal")
            case = build_case(dataset, settings.evaluation, job / "prepared",
                              settings.current_case, pointer / "snapshots",
                              evaluation_dataset=settings.dataset,
                              ppo_stress_study=published_ppo_study())
            from src.dashboard.case_site import render_case
            stage("Render and validate the immutable release")
            render_case(job / "prepared/case.json")
            stage("Verify the local publication")
            actual = json.loads((pointer / "snapshot-manifest.json").read_text())
            if actual["snapshot_id"] != case["manifest"]["snapshot_id"]:
                raise RuntimeError("Published snapshot differs from the prepared case")
            write_json(settings.current_case, case)
            write_json(prior_state, {"dataset": str(dataset)})
            status.update(status="complete", snapshot_id=actual["snapshot_id"], finished=utcnow(), local_only=True)
            write_json(trace, status)
            print(actual["snapshot_id"], flush=True)
            return case
        except Exception as error:
            status.update(status="failed", error=str(error), finished=utcnow())
            write_json(trace, status)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()
    rebuild(args.download, args.config)
