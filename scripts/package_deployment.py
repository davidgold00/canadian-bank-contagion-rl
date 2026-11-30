"""Package the saved site, retained snapshots and refresh function for Vercel."""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dashboard.case_site import validate_site
from src.research.provenance import digest


def package(source: Path, destination: Path) -> None:
    """Check every catalogued hash before replacing a local deployment bundle."""
    source = source.resolve()
    validate_site(source)
    manifest = json.loads((source / "snapshot-manifest.json").read_text())
    catalog = json.loads((source / "publication-catalog.json").read_text())
    if catalog["snapshot_id"] != manifest["snapshot_id"]:
        raise ValueError("Release and catalogue identities differ")
    for name, expected in catalog["files"].items():
        if digest(source / name) != expected:
            raise ValueError(f"Catalogue mismatch for {name}")
    config = json.loads(Path("vercel.json").read_text())
    config.update(buildCommand="", installCommand="", framework=None, outputDirectory="public")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        payload = Path(temporary) / "bundle"
        shutil.copytree(source, payload / "public")
        shutil.copytree("src", payload / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        api = payload / "api"
        api.mkdir()
        shutil.copyfile("api/refresh.py", api / "refresh.py")
        shutil.copyfile("pyproject.toml", payload / "pyproject.toml")
        settings = json.loads(Path("configs/research-case.json").read_text())
        settings["current_case"] = "artifacts/current/case.json"
        case = payload / settings["current_case"]
        case.parent.mkdir(parents=True)
        shutil.copyfile(source / manifest["case_url"].strip("/") / "case.json", case)
        (payload / "configs").mkdir()
        (payload / "configs/research-case.json").write_text(json.dumps(settings, indent=2) + "\n")
        (payload / "vercel.json").write_text(json.dumps(config, indent=2) + "\n")
        previous = Path(temporary) / "previous"
        if destination.exists():
            # Replace only an existing deployment bundle created by this command.
            if not any((destination / subdir / "publication-catalog.json").is_file() for subdir in (".", "public")):
                raise ValueError(f"Destination contains unrelated files: {destination}")
            destination.rename(previous)
        try:
            payload.rename(destination)
        except OSError:
            if previous.exists():
                previous.rename(destination)
            raise
    print(f"Prepared {destination} for {manifest['snapshot_id']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("build/current"))
    parser.add_argument("--output", type=Path, default=Path("build/deploy"))
    args = parser.parse_args()
    package(args.source, args.output)
