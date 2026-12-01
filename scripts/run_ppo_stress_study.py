"""Run the frozen PPO score ablation, or verify its saved ledger evidence."""

import argparse
import fcntl
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("MPLCONFIGDIR", str(Path("build/matplotlib").resolve()))

from src.research.ppo_stress_study import collect, load_protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--integration", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", type=Path, help="regenerate and check an existing full run")
    args = parser.parse_args()
    protocol = load_protocol()
    if args.verify:
        from src.research.ppo_stress_results import summarize

        summarize(args.verify, protocol, verify=True)
        return
    stage = "integration" if args.integration else "full"
    output = args.output or Path("build/ppo-stress-observation-v1") / stage
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        collect(output, protocol, args.workers, args.integration)
        if not args.integration:
            from src.research.ppo_stress_results import summarize

            summarize(output, protocol)


if __name__ == "__main__":
    main()
