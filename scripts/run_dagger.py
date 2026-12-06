"""Collect, train, and evaluate DAgger on the original paired closed-loop scenarios."""

import argparse
from pathlib import Path

from hwil.config import resolve_data_root
from hwil.dagger_report import write_dagger_report
from hwil.dagger_run import run_dagger

REPO_DIR = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--through-iteration", type=int, help="Stop after measuring this round")
    parser.add_argument("--results-dir", type=Path, default=REPO_DIR / "results")
    args = parser.parse_args()
    data_root = resolve_data_root()
    _, provenance, summaries = run_dagger(args.config, data_root, REPO_DIR, args.through_iteration)
    if len(summaries) == provenance["config"]["dagger"]["iterations"]:
        write_dagger_report(data_root, args.results_dir, provenance, summaries)


if __name__ == "__main__":
    main()
