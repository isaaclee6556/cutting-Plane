"""
Feasibility-only batch runner (M18): thin wrapper around run_matrix.py's
engine with mode="feasibility" locked in, so a user never has to remember
--mode (and can't accidentally pick the wrong one). Runs the same 9-method
registry (methods.py) as the optimality side, stopping at the first
feasible point instead of pursuing an optimality proof.

Reuses run_matrix.py's resume/retry/parallel-subprocess/JSONL-append
machinery unchanged; the only thing specific to this script is the Excel
shape it builds at the end (aggregate.rebuild_feasibility_workbook): a
single "Benchmark Results" sheet matching the pre-M13 results_logger.py
layout (Instance/Type/Method/Seed/Iterations/Cuts Added/Perturbations/
Result/Time/Remark) plus the 5 per-phase timing columns, with no Config/Per
Instance/Per Method/Paired Stats sheets -- those are either optimality-only
concepts or new sheets the old feasibility pipeline never had.

Default --seeds is [0, 1, 2, 3, 4] (M21: --seeds now selects the FP
perturbation seed, with Gurobi Seed fixed at 0 for every run regardless
of method or seed -- see methods.resolve_seeds()) -- pass a single value
(e.g. --seeds 0) for a quicker single-seed run.

Default --time-limit is 1800s (30 min) per (instance, method, seed) -- the
main Feasibility experiment's budget (M19); pass --time-limit explicitly to
override it (e.g. for a quick smoke test).

Output defaults to experiments/results/feasibility/ (kept separate from
run_optimality.py's experiments/results/optimality/ -- see run_batch()'s
mode guard in run_matrix.py for why mixing them in one --out is rejected).

Usage:
    python experiments/run_feasibility.py --limit 30 --time-limit 120
    python experiments/run_feasibility.py --seeds 0 1 2 --time-limit 300 --workers 4
    python experiments/run_feasibility.py --out results/feasibility/foo.xlsx --methods Plain NoGood
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_matrix import build_parser, run_batch  # noqa: E402
from aggregate import rebuild_feasibility_workbook  # noqa: E402

DEFAULT_OUT_DIR = Path(__file__).parent / "results" / "feasibility"


def main() -> None:
    ap = build_parser(include_mode=False, default_tag="feasibility", default_seeds=(0, 1, 2, 3, 4),
                       default_time_limit=1800.0)
    args = ap.parse_args()
    run_batch(args, mode="feasibility", rebuild_fn=rebuild_feasibility_workbook,
              default_out_dir=DEFAULT_OUT_DIR, write_config_sheet=False)


if __name__ == "__main__":
    main()
