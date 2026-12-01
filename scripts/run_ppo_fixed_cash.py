"""Reproduce or verify the validation-matched fixed-cash benchmark."""

import argparse
import fcntl
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("MPLCONFIGDIR", str(Path("build/matplotlib").resolve()))

from src.research.ppo_fixed_cash import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="generate evidence in a new run directory")
    mode.add_argument("--verify", type=Path, help="replay and verify an existing run")
    args = parser.parse_args()
    if args.verify:
        run(args.verify, verify=True)
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / ".run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if any(path.name != ".run.lock" for path in args.output.iterdir()):
                parser.error("--output must be a new or empty run directory")
            run(args.output)


if __name__ == "__main__":
    main()
