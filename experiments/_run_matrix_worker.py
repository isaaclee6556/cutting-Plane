"""
Runs exactly one (instance, method, seed) job and prints one line of JSON
to stdout. Launched as its own subprocess by run_matrix.py so a hung or
crashed run can be killed/caught without taking down the batch (same
pattern as run_all_benchmarks.py's per-instance subprocess).

CLI: python _run_matrix_worker.py <instance_path> <method_name> <seed>
                                   <time_limit> <use_gurobi_seed:0|1> <mode>
                                   [checkpoint_path]

checkpoint_path (M19, optional): if given, periodically (throttled, atomic
write) persists a progress snapshot there while feasibility_pump() runs, so
that if this subprocess gets killed by run_matrix.py's external timeout, the
parent can recover real partial stats instead of an all-zero row -- see
run_matrix.py's run_one() for the recovery side. Deleted on a normal return;
any stale file from a previous killed attempt at this exact path is deleted
at the start, so it's never misread as belonging to the current attempt.

seed/use_gurobi_seed -> actual (fp_seed, gurobi_seed) (M21): see
methods.resolve_seeds() -- feasibility mode treats `seed` as the FP
perturbation seed with Gurobi Seed fixed at 0; optimality mode is
unchanged (FP seed fixed at 42, Gurobi Seed = `seed` iff use_gurobi_seed).
Both resolved values are always included in the returned row (fp_seed/
gurobi_seed), even for skipped_genint, so the actually-applied seeds are
traceable regardless of outcome.
"""
from __future__ import annotations
import datetime
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import gurobipy as gp
from gurobipy import GRB

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from methods import METHODS, fp_kwargs, resolve_seeds  # noqa: E402
from structural_fp.fp_loop import feasibility_pump  # noqa: E402

EMPTY_ROW = dict(
    reason=None, feasible=False, proved_optimal=False,
    best_obj=None, bound=None, gap=None,
    first_feasible_iter=None, first_feasible_time=None,
    n_feasible_found=0, n_incumbent_updates=0,
    iterations=0, perturbations=0, cuts_added=0, cuts_by_type={},
    face_probe_cuts=0, probe_vertex_cuts=0, fallback_cuts=0,
    time_sec=0.0,
    time_pump_sec=0.0, time_face_probe_sec=0.0,
    time_structure_detect_sec=0.0, time_cut_insert_sec=0.0, time_bound_sec=0.0,
    partial=False,
    fp_seed=None, gurobi_seed=None,
)

# Post-ship review item 4: this is a MINIMUM disk-write interval, not a
# guaranteed MAXIMUM data-loss bound. It only limits write frequency when
# checkpoint_fn is actually *called* often; it cannot shorten a single
# call site's own gap between checkpoints -- e.g. the batch loop that
# idx.insert()s every confirmed face-probe corner only calls checkpoint_fn
# once per corner, so if one insert() call itself runs long (observed up
# to ~150s+ on this project's largest instances), that whole duration can
# be lost on an external kill, far more than 2s. The real worst-case bound
# is the duration of the single longest uninterruptible operation between
# two checkpoint call sites (an idx.insert(), a cuts_from_index()+
# dominance_prune() pass, or one TimeLimit-capped Gurobi optimize() call),
# not this constant -- deliberately not forcing finer-grained interruption
# of those calls themselves, since that would need restructuring code this
# fix is explicitly not meant to touch, for a loss window that in practice
# is already rare and bounded by the instance's own size.
CHECKPOINT_MIN_INTERVAL_SEC = 2.0


def _n_general_int(model: gp.Model) -> int:
    return sum(1 for v in model.getVars()
               if v.VType == GRB.INTEGER and not (v.LB >= 0 and v.UB <= 1))


def _n_binary_equivalent(model: gp.Model) -> int:
    """
    Count of variables this project treats as binary -- matches
    fp_loop._require_binary()'s own acceptance test exactly: VType==
    BINARY, or VType==INTEGER with bounds inside [0, 1]. model.NumBinVars
    alone undercounts this (post-ship review round 3, item 4): MPS files
    commonly declare a 0/1 column without an explicit BV bound record,
    which Gurobi's reader keeps typed INTEGER rather than promoting to
    BINARY -- confirmed directly on this project's own PACE Pilot 02
    instances (p0201/10teams/s100/bab3/scpm1): every one of them has
    NumBinVars==0 despite every discrete variable actually being 0/1
    (VType='I', LB=0.0, UB=1.0). The FP algorithm itself was never
    affected (_integer_var_names()/_require_binary() already use this
    same VType-or-bounds test, not NumBinVars) -- only n_bin, a reporting
    field, was wrong.
    """
    return sum(1 for v in model.getVars()
               if v.VType == GRB.BINARY or (v.VType == GRB.INTEGER and v.LB >= 0 and v.UB <= 1))


def _make_checkpoint_writer(checkpoint_path: Optional[str]):
    """
    Returns a throttled, atomic-write callback for feasibility_pump()'s
    checkpoint_fn, or None if no path was given. Throttling (skip unless
    >= CHECKPOINT_MIN_INTERVAL_SEC since the last actual disk write) and
    atomicity (write to a .tmp sibling, then os.replace -- never a
    half-written file at the real path) both live here, not in fp_loop.py,
    since they're an operational concern of *this* worker, not something
    the core algorithm needs to know about.
    """
    if checkpoint_path is None:
        return None
    path = Path(checkpoint_path)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    state = {"last_write": None}  # None means "never written yet" -- always
    # write on the very first call, regardless of what time.monotonic()'s
    # arbitrary reference point happens to be (it's not epoch time, so
    # comparing against a literal 0.0 would wrongly throttle the first call
    # on platforms where monotonic() starts from a large boot-relative value).

    def _write(snapshot: dict) -> None:
        now = time.monotonic()
        if state["last_write"] is not None and now - state["last_write"] < CHECKPOINT_MIN_INTERVAL_SEC:
            return
        state["last_write"] = now
        tmp_path.write_text(json.dumps(snapshot))
        os.replace(tmp_path, path)

    return _write


def run_job(instance_path: str, method_name: str, seed: int,
            time_limit: float, use_gurobi_seed: bool, mode: str = "optimality",
            checkpoint_path: Optional[str] = None) -> dict:
    if checkpoint_path is not None:
        # Clear any stale leftover from a previous killed attempt at this
        # exact (instance, method, seed) -- never misread as belonging to
        # *this* attempt if this one dies before writing its own first
        # checkpoint.
        Path(checkpoint_path).unlink(missing_ok=True)

    model = gp.read(instance_path)
    model.setParam("OutputFlag", 0)
    model.setParam("Threads", 1)  # fair, reproducible per-run timing

    # n_bin (post-ship review round 3, item 4): model.NumBinVars alone
    # undercounts this -- see _n_binary_equivalent()'s own docstring for
    # why (MPS 0/1 columns without an explicit BV marker read back as
    # INTEGER, not BINARY; this project treats both the same way).
    n_bin = _n_binary_equivalent(model)
    # Gurobi's NumIntVars counts *all* integer-typed vars, including ones
    # VType==BINARY (confirmed empirically) -- so continuous count is
    # NumVars - NumIntVars, not NumVars - NumBinVars - NumIntVars (that
    # double-subtracts binaries and can go negative).
    n_cont = model.NumVars - model.NumIntVars
    n_cons = model.NumConstrs
    inst_type = "IP" if n_cont == 0 else "MIP"
    n_genint = _n_general_int(model)

    spec = METHODS[method_name]
    cut_mode, probe_k = spec["cut_mode"], spec["probe_k"]
    fp_seed, gurobi_seed = resolve_seeds(mode, seed, use_gurobi_seed)

    meta = dict(
        type=inst_type, n_bin=n_bin, n_cont=n_cont, n_cons=n_cons, n_genint=n_genint,
        cut_mode=cut_mode, probe_k=probe_k, mode=mode,
        timestamp=datetime.datetime.now().isoformat(timespec="seconds"),
    )

    # Cut-dependent methods can't run on general-integer instances
    # (feasibility_pump's own binary guard would raise); only cut_mode=
    # "none" with no probing (i.e. "Plain") is safe there, and that
    # restriction stays regardless of method (matches run_all_benchmarks.py's
    # existing skipped_genint policy). error_note carries the actual count,
    # matching run_all_benchmarks.py/log_skipped()'s old wording -- lost
    # entirely in the M13 rewrite's generic "contains general integer
    # variables" text (post-ship review round 3, item 5).
    if n_genint > 0 and not (cut_mode == "none" and probe_k == 0):
        note = f"{n_genint} general integer variable(s) (not 0/1)"
        row = dict(EMPTY_ROW, reason="skipped_genint", fp_seed=fp_seed, gurobi_seed=gurobi_seed,
                   error_note=note)
        return dict(meta, **row)

    checkpoint_fn = _make_checkpoint_writer(checkpoint_path)
    kwargs = fp_kwargs(method_name, time_limit=time_limit, random_seed=fp_seed, mode=mode,
                        checkpoint_fn=checkpoint_fn)
    if gurobi_seed is not None:
        kwargs["gurobi_seed"] = gurobi_seed
    res = feasibility_pump(model, **kwargs)
    row = dict(
        reason=res.reason, feasible=res.feasible, proved_optimal=res.proved_optimal,
        best_obj=res.best_obj, bound=res.bound, gap=res.gap,
        first_feasible_iter=res.first_feasible_iter, first_feasible_time=res.first_feasible_time,
        n_feasible_found=res.n_feasible_found, n_incumbent_updates=res.n_incumbent_updates,
        iterations=res.iterations, perturbations=res.perturbations,
        cuts_added=res.cuts_added, cuts_by_type=dict(res.cuts_by_type),
        face_probe_cuts=res.face_probe_cuts, probe_vertex_cuts=res.probe_vertex_cuts,
        fallback_cuts=res.fallback_cuts, time_sec=res.time_sec,
        time_pump_sec=res.time_pump_sec, time_face_probe_sec=res.time_face_probe_sec,
        time_structure_detect_sec=res.time_structure_detect_sec,
        time_cut_insert_sec=res.time_cut_insert_sec, time_bound_sec=res.time_bound_sec,
        partial=False, fp_seed=fp_seed, gurobi_seed=gurobi_seed,
    )
    if checkpoint_path is not None:
        # Normal return -- nothing left to recover from, clean up (never
        # leave a stray checkpoint file lying around after a successful run).
        Path(checkpoint_path).unlink(missing_ok=True)
    return dict(meta, **row)


def main() -> None:
    args = sys.argv[1:8]
    instance_path, method_name, seed_str, time_limit_str, use_gseed_str, mode = args[:6]
    checkpoint_path = args[6] if len(args) > 6 and args[6] else None
    out = run_job(
        instance_path, method_name, int(seed_str),
        float(time_limit_str), use_gseed_str == "1", mode,
        checkpoint_path,
    )
    print(json.dumps(out))


if __name__ == "__main__":
    main()
