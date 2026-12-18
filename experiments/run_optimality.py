"""
Optimality-search batch runner (M18): thin wrapper around run_matrix.py's
engine with mode="optimality" locked in, so a user never has to remember
--mode. This is the same pipeline run_matrix.py has always run (JSONL
append, xlsx rebuilt from it, resume/retry, per-run subprocess isolation) --
nothing about the optimality side changed, this just gives it a dedicated
entry point to sit next to run_feasibility.py.

Output defaults to experiments/results/optimality/ (kept separate from
run_feasibility.py's experiments/results/feasibility/ -- see run_batch()'s
mode guard in run_matrix.py for why mixing them in one --out is rejected).

Usage:
    python experiments/run_optimality.py --limit 30 --seeds 0 1 --time-limit 120
    python experiments/run_optimality.py --seeds 0 1 2 3 4 --time-limit 300 --workers 4
    python experiments/run_optimality.py --out results/optimality/foo.xlsx --methods Plain NoGood
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_matrix import build_parser, run_batch  # noqa: E402
from aggregate import rebuild_workbook  # noqa: E402

DEFAULT_OUT_DIR = Path(__file__).parent / "results" / "optimality"


def main() -> None:
    ap = build_parser(include_mode=False, default_tag="optimality")
    args = ap.parse_args()
    run_batch(args, mode="optimality", rebuild_fn=rebuild_workbook,
              default_out_dir=DEFAULT_OUT_DIR, write_config_sheet=True)


if __name__ == "__main__":
    main()
