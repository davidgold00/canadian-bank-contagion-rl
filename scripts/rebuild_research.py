"""Rebuild and publish one local case using the verified, frozen comparison."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
import sys
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.research.config import CONFIG_PATH, load_research_config
from src.research.provenance import digest, object_id, prepare_dataset, utcnow, verify_case_evidence, write_json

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


def published_ppo_exposure() -> list:
    """Keep exact post-fill observations from the verified v1 results table."""
    with (PPO_STUDY / "run/results.csv").open(newline="") as stream:
        return [
            {"fold": row["fold"], "policy": row["policy"], "seed": int(float(row["seed"])) if row["seed"] else None,
             **{band: float(row[f"{band}_post_fill"]) if row[f"{band}_post_fill"] else None
                for band in ("low", "middle", "high")}}
            for row in csv.DictReader(stream)
        ]


def published_fixed_cash() -> dict:
    """Attach validated, immutable follow-up evidence without running new experiments."""
    root = Path("experiments/ppo-fixed-cash-v1")
    run = root / "run"
    manifest = json.loads((run / "manifest.json").read_text())
    summary = json.loads((run / "summary.json").read_text())
    parent = json.loads((PPO_STUDY / "run/summary.json").read_text())
    if (manifest["id"] != summary["id"]
            or manifest["id"] != object_id({key: value for key, value in manifest.items() if key != "id"})
            or manifest["parent_evidence"] != parent["provenance"]
            or digest(run / "validation.json") != manifest["validation_sha256"]
            or any(digest(root / name) != sha for name, sha in manifest["protocol_sha256"].items())
            or any(digest(run / name) != sha for name, sha in manifest["ledger_sha256"].items())):
        raise ValueError("Fixed-cash study differs from its provenance")
    with (run / "results.csv").open(newline="") as stream:
        results = [
            {key: (value if key in ("fold", "policy") else float(value) if value else None)
             for key, value in row.items()}
            for row in csv.DictReader(stream)
        ]
    return {"manifest": manifest, "summary": summary,
            "protocol": json.loads((root / "protocol.json").read_text()),
            "protocol_text": (root / "protocol.md").read_text(),
            "validation": json.loads((run / "validation.json").read_text()),
            "results": results, "results_csv": (run / "results.csv").read_text()}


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


def rebuild(download: bool = False, config: str | Path = CONFIG_PATH, *, capture_live: bool = False) -> dict:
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
            previous_case = (json.loads(settings.current_case.read_text())
                             if settings.current_case.is_file() else None)
            live_snapshot = previous_case.get("live_snapshot") if previous_case and not download else None
            if live_snapshot or (capture_live and previous_case):
                verify_case_evidence(previous_case)
            if capture_live:
                from src.research.live_refresh import RefreshReference, update_observations

                if previous_case is None:
                    raise ValueError("Prepare a research case before capturing current market data")
                stage("Capture the latest verified market reading")
                captured = update_observations(RefreshReference.from_case(previous_case))
                if live_snapshot and captured["feature_date"] < live_snapshot["feature_date"]:
                    raise ValueError("Provider inputs are older than the published market reading")
                live_snapshot = captured
            from src.research.case import build_case
            stage("Prepare the current paper path and proposal")
            case = build_case(dataset, settings.evaluation, job / "prepared",
                              settings.current_case, pointer / "snapshots",
                              evaluation_dataset=settings.dataset,
                              ppo_stress_study=published_ppo_study(),
                              ppo_stress_exposure=published_ppo_exposure(),
                              ppo_fixed_cash=published_fixed_cash(), live_snapshot=live_snapshot)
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
    parser.add_argument("--capture-live", action="store_true",
                        help="publish the latest complete provider check alongside the frozen studies")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()
    rebuild(args.download, args.config, capture_live=args.capture_live)
