from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT / "rank_admission_covariance" / "beamspace_type2" / "network_scale"
REFERENCE = "https://github.com/ShangGuanJianGuo/two-timescale-role-aware-csi.git"
REFERENCE_COMMIT = "adb5e39ede81f8d67000730112c7a881105764dd"
SCALES = ("4x4", "8x8", "8x12")


def prepare_reference():
    if os.environ.get("MULTITRP_REFERENCE"):
        return
    checkout = ROOT / "reference"
    if not checkout.exists():
        subprocess.run(["git", "clone", REFERENCE, str(checkout)], check=True)
        subprocess.run(["git", "-C", str(checkout), "checkout", "--detach", REFERENCE_COMMIT], check=True)


def run(script, *args):
    subprocess.run([sys.executable, "-B", str(EXPERIMENT / script), *map(str, args)],
                   cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description="Reproduce the Multi-TRP beamspace network-scale study.")
    parser.add_argument("--pilot", action="store_true", help="Run one physical window per scale and numerical checks.")
    parser.add_argument("--workers", type=int, default=2, help="Parallel physical windows per scale.")
    parser.add_argument("--learning-workers", type=int, default=2)
    args = parser.parse_args()
    if min(args.workers, args.learning_workers) < 1:
        parser.error("Worker counts must be positive.")
    os.environ["MULTITRP_LEARNING_WORKERS"] = str(args.learning_workers)
    prepare_reference()
    run("verify.py")
    for scale in SCALES:
        if args.pilot:
            run("study.py", scale, "--pilot", "--workers", 1)
        else:
            run("study.py", scale, "--workers", args.workers)
            run("evaluate.py", scale)
            run("width.py", scale)
            run("rank.py", scale)
    if not args.pilot:
        run("report.py")


if __name__ == "__main__":
    main()
