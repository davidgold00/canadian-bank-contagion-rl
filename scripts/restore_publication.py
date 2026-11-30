"""Restore immutable pinned cases from the production file and hash catalogue."""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.research.config import load_research_config

BASE = load_research_config().production_url


def fetch(path: str) -> bytes:
    """Read one artifact from the configured production publication."""
    with urlopen(BASE + "/" + path, timeout=30) as response:
        return response.read()


def restore(pointer: Path = Path("build/current")) -> None:
    """Stage verified bytes separately and point at them only after the complete restore."""
    if pointer.exists() or pointer.is_symlink():
        raise ValueError("Restore expects a fresh publication directory")
    try:
        catalog = json.loads(fetch("publication-catalog.json"))
    except HTTPError as error:
        if error.code != 404:
            raise
        try:
            fetch("snapshot-manifest.json")
        except HTTPError as missing:
            if missing.code == 404:
                print("First transition from the legacy publication.")
                return
            raise
        raise ValueError("Published case exists without its archive catalogue") from error
    files = catalog.get("files")
    if catalog.get("schema_version") != 1 or not isinstance(files, dict) or not files:
        raise ValueError("Invalid publication catalogue")
    pointer.parent.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="restored-", dir=pointer.parent))
    try:
        total = 0
        # Multiple pinned cases can reference the same verified bytes.
        seen: dict[str, Path] = {}
        for name, expected in files.items():
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or len(path.parts) < 3 or path.parts[0] != "snapshots":
                raise ValueError("Invalid publication catalogue path")
            dest = root / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            if expected in seen:
                os.link(seen[expected], dest)
            else:
                payload = fetch(name)
                if hashlib.sha256(payload).hexdigest() != expected:
                    raise ValueError("Published artifact hash mismatch: " + name)
                dest.write_bytes(payload)
                seen[expected] = dest
            total += dest.stat().st_size
            if total > 500_000_000:
                raise ValueError("Archive exceeds the restore size limit")
        pointer.symlink_to(root.name, target_is_directory=True)
    except BaseException:
        shutil.rmtree(root)
        raise
    print(f"Restored {len(files)} published files with verified hashes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("build/current"))
    restore(parser.parse_args().directory)
