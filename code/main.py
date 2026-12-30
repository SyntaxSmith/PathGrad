"""One entry point for the reviewer examples and archived-result analysis."""
import os
import sys

# Defaults for every launcher: run, run_water and Code Ocean's generated run file.
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.dont_write_bytecode = True

import argparse
import importlib.metadata
import platform
import subprocess
import time

from paths import DATA, RESULTS
from records import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", default="quick",
                        choices=["quick", "analysis", "toy", "copper", "water", "check"])
    args = parser.parse_args(sys.argv[1:2])
    extra = sys.argv[2:]
    if args.task in ("quick", "analysis", "check") and extra:
        parser.error("unrecognized arguments: " + " ".join(extra))
    started = time.perf_counter()
    print(f"Task: {args.task}\nInputs: {DATA}\nOutputs: {RESULTS}", flush=True)
    if args.task in ("quick", "check"):
        from check import run as check
        check()
    if args.task in ("quick", "analysis"):
        from analysis import run as analyze
        analyze()
    if args.task in ("quick", "toy"):
        from toy import main as toy
        toy(extra)
    if args.task == "quick":
        # Separate process keeps the paper toy's float32 and MD's float64 independent.
        subprocess.run([sys.executable, "-u", __file__, "copper", "--out", "copper_demo"], check=True)
    if args.task == "copper":
        from train_copper import main as copper
        copper(extra)
    if args.task == "water":
        from train_water import main as water
        water(extra)
    report = dict(task=args.task, status="complete", seconds=time.perf_counter()-started,
                  python=sys.version, platform=platform.platform(),
                  packages={name: importlib.metadata.version(name) for name in
                            ("jax", "jaxlib", "numpy", "scipy", "matplotlib")})
    write_json(RESULTS / f"{args.task}_run.json", report)
    print(f"Complete ({report['seconds']:.1f} s). Results: {RESULTS}", flush=True)


if __name__ == "__main__":
    main()
