"""
Batch runner for the method matrix (M13/M13.1): every (instance, method,
seed) combination is one run, launched as its own subprocess via
_run_matrix_worker.py (real OS-level timeout + crash isolation -- a hung or
crashed run can't take the whole batch down), optionally in parallel.

Raw results are appended one JSON line at a time to a companion .jsonl file
next to --out (flushed+fsynced after every run -- see aggregate.append_jsonl)
rather than loaded/saved as xlsx per row: re-saving an xlsx workbook costs
more the bigger it already is, so appending one row at a time that way is
O(n) per row / O(n^2) overall (measured: ~3.2s per append at 10k existing
rows) and, since openpyxl's save isn't atomic, a run killed mid-save can
leave the whole workbook corrupted. The JSONL is the actual source of
truth; the xlsx (Runs + summary sheets) is rebuilt from it once at the end
of the batch, or any time via `python experiments/aggregate.py <out.xlsx>`.

Resumable: a (instance, method, seed) already present in the JSONL is
skipped, so an interrupted run can just be re-invoked with the same --out.

Usage:
    python experiments/run_matrix.py --limit 30 --seeds 0 1 --time-limit 120
    python experiments/run_matrix.py --seeds 0 1 2 3 4 --time-limit 300 --workers 4
    python experiments/run_matrix.py --out results/foo.xlsx --methods Plain NoGood
"""
from __future__ import annotations
import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from methods import METHODS, METHOD_ORDER, COMMON, resolve_seeds  # noqa: E402
from aggregate import (  # noqa: E402
    jsonl_path_for, read_jsonl, append_jsonl, rebuild_workbook,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKER = Path(__file__).parent / "_run_matrix_worker.py"
DEFAULT_DIR = Path(__file__).parent / "binary_instances"

EXT_PRIORITY = [".mps.gz", ".mps", ".lp.gz", ".lp"]


def git_short_hash() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


def base_name(p: Path) -> str:
    n = p.name
    for ext in EXT_PRIORITY:
        if n.endswith(ext):
            return n[: -len(ext)]
    return p.stem


def discover_instances(d: Path) -> list[Path]:
    groups: dict[str, dict[str, Path]] = {}
    for p in d.iterdir():
        if not p.is_file():
            continue
        for ext in EXT_PRIORITY:
            if p.name.endswith(ext):
                groups.setdefault(p.name[: -len(ext)], {})[ext] = p
                break
    chosen = []
    for base in sorted(groups):
        for ext in EXT_PRIORITY:
            if ext in groups[base]:
                chosen.append(groups[base][ext])
                break
    return chosen


# Fields recovered from a checkpoint (M19) -- see _run_matrix_worker.py's
# _checkpoint snapshot shape and fp_loop.py's _checkpoint() closure. Anything
# NOT in a checkpoint snapshot (meta fields the worker only computes once it
# starts, like n_bin/n_cont/n_cons/type) stays None/unknown either way, since
# a subprocess killed before even finishing model setup never had them.
_CHECKPOINT_FIELDS = (
    "iterations", "cuts_added", "perturbations", "cuts_by_type",
    "face_probe_cuts", "probe_vertex_cuts", "fallback_cuts",
    "time_sec", "time_pump_sec", "time_face_probe_sec",
    "time_structure_detect_sec", "time_cut_insert_sec", "time_bound_sec",
    "best_obj", "bound", "n_feasible_found", "n_incumbent_updates",
)


def _killed_row(reason: str, mode: str, method: str, checkpoint_path: Optional[Path],
                 error_note: Optional[str] = None,
                 fp_seed: Optional[int] = None, gurobi_seed: Optional[int] = None) -> dict:
    """
    Build the row for a subprocess that never returned a normal result
    (external timeout or non-zero exit) -- reason stays "timeout"/"error"
    exactly as before (M19 doesn't change that distinction). If a checkpoint
    (M19) was left behind, recover real partial stats from it (partial=True);
    otherwise every stat field is None -- not 0 -- so "genuinely zero" and
    "lost because nothing was ever checkpointed" are never confused (a run
    killed before its first checkpoint, e.g. during model loading, truly has
    no recoverable stats at all).

    fp_seed/gurobi_seed (M21): the worker never got to report these itself
    (it died or produced nothing usable), but they're fully determined by
    the job's own (mode, seed, use_gurobi_seed) via methods.resolve_seeds()
    -- the caller (run_one()) passes them straight through so the actually-
    intended seeds stay traceable even for a killed/errored run.
    """
    base = dict(reason=reason, feasible=False, proved_optimal=False,
                best_obj=None, bound=None, gap=None,
                first_feasible_iter=None, first_feasible_time=None,
                n_feasible_found=None, n_incumbent_updates=None,
                iterations=None, perturbations=None, cuts_added=None, cuts_by_type=None,
                face_probe_cuts=None, probe_vertex_cuts=None, fallback_cuts=None,
                time_sec=None,
                time_pump_sec=None, time_face_probe_sec=None,
                time_structure_detect_sec=None, time_cut_insert_sec=None, time_bound_sec=None,
                type=None, n_bin=None, n_cont=None, n_cons=None, n_genint=None, mode=mode,
                cut_mode=METHODS[method]["cut_mode"], probe_k=METHODS[method]["probe_k"],
                timestamp=datetime.datetime.now().isoformat(timespec="seconds"),
                partial=False, fp_seed=fp_seed, gurobi_seed=gurobi_seed)
    if error_note is not None:
        base["error_note"] = error_note

    if checkpoint_path is not None and checkpoint_path.exists():
        try:
            snap = json.loads(checkpoint_path.read_text())
            for field in _CHECKPOINT_FIELDS:
                if field in snap:
                    base[field] = snap[field]
            base["partial"] = True
        except (json.JSONDecodeError, OSError):
            # Incompletely-written or unreadable -- never trust a partial/
            # corrupt checkpoint as real data; fall through with the
            # all-None row already built above.
            pass
        finally:
            checkpoint_path.unlink(missing_ok=True)  # best-effort cleanup
    # Post-ship review item 5: a recovered optimality-mode checkpoint can
    # carry a real best_obj/n_feasible_found from an incumbent found before
    # the kill -- feasible=False (the hardcoded default above) would then
    # contradict its own best_obj, understating what the run actually
    # accomplished. Mirrors how a *normal* completion derives `feasible`
    # (_finish(): `U is not None`). Feasibility mode has no such case: it
    # returns immediately the moment a point is confirmed feasible, so a
    # row that needed recovery at all can never have actually found one.
    if mode == "optimality" and base.get("best_obj") is not None:
        base["feasible"] = True
    return base


def run_one(instance_path: Path, method: str, seed: int, time_limit: float, use_gseed: bool,
            mode: str = "optimality", checkpoint_path: Optional[Path] = None,
            subprocess_grace_sec: float = 60.0) -> dict:
    # M21: resolved independently of whatever the worker subprocess itself
    # manages to report -- a killed/errored run still gets its actually-
    # intended seeds recorded (see _killed_row's fp_seed/gurobi_seed note).
    fp_seed, gurobi_seed = resolve_seeds(mode, seed, use_gseed)

    cmd = [sys.executable, str(WORKER), str(instance_path), method, str(seed),
           str(time_limit), "1" if use_gseed else "0", mode]
    if checkpoint_path is not None:
        cmd.append(str(checkpoint_path))
        # Post-ship review item 5: delete any stale leftover *here*, before
        # the subprocess even starts, rather than relying solely on the
        # worker's own startup cleanup -- if this attempt's worker process
        # gets killed before it reaches that line itself (e.g. OS-level
        # resource exhaustion within the first few ms), a previous attempt's
        # checkpoint would otherwise still be sitting at this exact path and
        # get misread as belonging to *this* attempt.
        checkpoint_path.unlink(missing_ok=True)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd, cwd=PROJECT_ROOT, capture_output=True, text=True,
            timeout=time_limit + subprocess_grace_sec,
        )
    except subprocess.TimeoutExpired:
        row = _killed_row("timeout", mode, method, checkpoint_path,
                           fp_seed=fp_seed, gurobi_seed=gurobi_seed)
        row["time_wall_sec"] = time.perf_counter() - t0
        return row
    time_wall_sec = time.perf_counter() - t0
    if proc.returncode != 0 or not proc.stdout.strip():
        note = (proc.stderr or "").strip().splitlines()
        row = _killed_row("error", mode, method, checkpoint_path,
                           error_note=(note[-1] if note else f"exit {proc.returncode}")[:300],
                           fp_seed=fp_seed, gurobi_seed=gurobi_seed)
        row["time_wall_sec"] = time_wall_sec
        return row
    try:
        row = json.loads(proc.stdout.strip().splitlines()[-1])
    except json.JSONDecodeError:
        # Post-ship review item 5: returncode==0 with non-empty stdout that
        # still isn't valid JSON on its last line is not something that
        # should have happened (the worker's only stdout write is
        # print(json.dumps(out))) -- but an uncaught exception here would
        # crash this job's whole ThreadPoolExecutor task, losing a result
        # that could otherwise still carry a usable checkpoint. Treat it
        # the same as any other worker-side failure instead.
        row = _killed_row("error", mode, method, checkpoint_path,
                           error_note=proc.stdout.strip().splitlines()[-1][:300],
                           fp_seed=fp_seed, gurobi_seed=gurobi_seed)
        row["time_wall_sec"] = time_wall_sec
        return row
    row.setdefault("partial", False)
    # The worker already includes its own fp_seed/gurobi_seed (computed the
    # same way, from the same inputs) -- setdefault only fills them in for
    # an older worker/row shape that didn't, never overrides a real value.
    row.setdefault("fp_seed", fp_seed)
    row.setdefault("gurobi_seed", gurobi_seed)
    row["time_wall_sec"] = time_wall_sec
    return row


def _load_existing_keys(jsonl_path: Path, retry_failed: bool = False) -> set[tuple]:
    """
    (instance, method, seed) keys to treat as already done -- i.e. to skip
    on this invocation.

    By default every row counts as done, including reason="error"/"timeout"
    rows, which are infrastructure failures (a crashed subprocess, or one
    that didn't finish even with the +60s grace buffer -- possibly just bad
    luck from CPU contention with other parallel --workers, not necessarily
    a real property of that instance/method/seed), not a real algorithmic
    outcome -- so without retry_failed, a single transient failure anywhere
    in a ~9500-run batch would be stuck "done" forever. reason="skipped_genint"
    is deliberately NOT included here even with retry_failed=True: it's a
    deterministic decision (based only on the instance's own general-integer
    variable count and the method's cut_mode), so retrying it would always
    reproduce the identical skip -- it really is done.

    retry_failed=True drops error/timeout rows from the "done" set, so
    run_matrix.py will re-attempt them. The old row is never deleted (kept
    for visibility in the Runs sheet) -- aggregate.dedup_latest() is what
    keeps a subsequent successful retry from being double-counted alongside
    the stale failure when building the summary sheets.
    """
    rows = read_jsonl(jsonl_path)
    if retry_failed:
        rows = [r for r in rows if r.get("reason") not in ("error", "timeout")]
    return {(r["instance"], r["method"], int(r["seed"])) for r in rows}


def _write_config_sheet(path: Path, args: argparse.Namespace, mode: str) -> None:
    import gurobipy as gp
    import openpyxl
    if path.exists():
        wb = openpyxl.load_workbook(path)
    else:
        wb = openpyxl.Workbook()
        wb.remove(wb.active)
    if "Config" in wb.sheetnames:
        del wb["Config"]
    ws = wb.create_sheet("Config")
    ws.append(["key", "value"])
    rows = [
        ("date", datetime.date.today().isoformat()),
        ("git_commit", git_short_hash()),
        ("gurobi_version", ".".join(map(str, gp.gurobi.version()))),
        ("dir", str(args.dir)),
        ("limit", args.limit),
        ("instances", ",".join(args.instances) if args.instances else None),
        ("seeds", ",".join(map(str, args.seeds))),
        ("methods", ",".join(args.methods)),
        ("mode", mode),
        ("time_limit", args.time_limit),
        ("subprocess_grace_sec", args.subprocess_grace_sec),
        ("workers", args.workers),
        ("use_gurobi_seed", args.use_gseed),
        ("COMMON", json.dumps(COMMON)),
        ("METHODS", json.dumps(METHODS)),
    ]
    for k, v in rows:
        ws.append([k, v])
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def build_parser(include_mode: bool = True, default_tag: str = "matrix",
                  default_seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
                  default_time_limit: float = 300.0) -> argparse.ArgumentParser:
    """
    Shared CLI surface for run_matrix.py and the two mode-specific wrapper
    scripts (run_feasibility.py/run_optimality.py). `include_mode=False`
    drops --mode entirely (the wrappers lock it instead, so a user can't
    even attempt to override it into the wrong one by mistake) -- those
    scripts pass `mode` to run_batch() directly.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR,
                     help=f"instance directory to scan (default: {DEFAULT_DIR.name}/)")
    ap.add_argument("--limit", type=int, default=None,
                     help="only use the first N discovered instances")
    ap.add_argument("--instances", nargs="*", default=None,
                     help="explicit instance basenames (overrides --limit's selection, not --dir)")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(default_seeds))
    ap.add_argument("--methods", nargs="+", default=METHOD_ORDER, choices=METHOD_ORDER)
    if include_mode:
        ap.add_argument("--mode", choices=["feasibility", "optimality"], default="optimality",
                         help="feasibility_pump's own mode (default: optimality, matching "
                              "methods.COMMON) -- 'feasibility' stops at the first feasible "
                              "point instead of proving optimality. Always use a separate --out "
                              "file per mode: rows are keyed by (instance, method, seed) only, "
                              "not mode, so mixing both modes into the same file would make "
                              "_load_existing_keys()/dedup_latest() treat a feasibility-mode row "
                              "and an optimality-mode row for the same key as duplicates of "
                              "each other.")
    ap.add_argument("--time-limit", type=float, default=default_time_limit,
                     help="per-run wall-clock budget in seconds, handed to feasibility_pump "
                          f"and to the subprocess timeout (+--subprocess-grace-sec) "
                          f"(default: {default_time_limit})")
    ap.add_argument("--subprocess-grace-sec", type=float, default=60.0,
                     help="extra time beyond --time-limit before the external subprocess "
                          "watchdog kills a run (safety net for unexpected hangs, not a "
                          "second time budget for the algorithm itself -- see M19 in "
                          "CLAUDE.md for how big an overshoot the internal time_limit check "
                          "can still legitimately have). Default 60s, same as before M19.")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                     help="parallel subprocess workers -- set to the CPU count PACE allocated "
                          "this job (default: local cpu_count - 1)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--tag", type=str, default=default_tag)
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    ap.add_argument("--retry-failed", action="store_true",
                     help="also re-attempt (instance, method, seed) combos whose existing "
                          "row has reason='error' or 'timeout' (a real algorithmic outcome, "
                          "or 'skipped_genint', still counts as done)")
    ap.add_argument("--gurobi-seed", dest="use_gseed", action="store_true", default=True)
    ap.add_argument("--no-gurobi-seed", dest="use_gseed", action="store_false")
    return ap


def run_batch(args: argparse.Namespace, mode: str = "optimality",
              rebuild_fn=rebuild_workbook, default_out_dir: Path | None = None,
              write_config_sheet: bool = True) -> None:
    """
    The actual batch loop, factored out of main() so run_feasibility.py/
    run_optimality.py can reuse it with a locked `mode`, their own default
    output directory, and (for feasibility) a different Excel-building
    function -- without duplicating any of the instance discovery/
    resume/parallel-subprocess/JSONL-append logic.
    """
    instances = discover_instances(args.dir)
    if args.instances:
        want = set(args.instances)
        instances = [p for p in instances if base_name(p) in want]
    elif args.limit:
        instances = instances[: args.limit]

    if not instances:
        print(f"No instances found under {args.dir} (after filtering).")
        return

    out_dir = default_out_dir or (Path(__file__).parent / "results")
    out_path = args.out or (
        out_dir / f"{datetime.date.today():%Y%m%d}_{git_short_hash()}_{args.tag}.xlsx"
    )
    jsonl_path = jsonl_path_for(out_path)

    # Guard against silently mixing modes into one file (M18): every row
    # written from here on always carries its own "mode" field (see
    # _run_matrix_worker.py), so a JSONL that already has rows from the
    # *other* mode is a clear sign of a wrong --out/--tag, not something to
    # paper over by proceeding anyway -- _load_existing_keys()/
    # dedup_latest() have no mode dimension in their (instance, method,
    # seed) key, so a feasibility row and an optimality row for the same
    # key would otherwise get treated as duplicates of each other.
    existing_rows = read_jsonl(jsonl_path)
    wrong_mode = sorted({r.get("mode") for r in existing_rows if r.get("mode") not in (None, mode)})
    if wrong_mode:
        raise SystemExit(
            f"{jsonl_path} already has rows with mode={wrong_mode} but this run is "
            f"mode={mode!r} -- use a different --out/--tag instead of mixing modes "
            "in one file."
        )

    # Guard against silently mixing seed schemes into one feasibility file
    # (M21): before this change, --seeds meant "Gurobi Seed" with FP's own
    # perturbation seed fixed at 42; now it means "FP perturbation seed"
    # with Gurobi Seed fixed at 0. Both schemes can produce a row with the
    # exact same `seed` integer that is actually a *different* run -- the
    # (instance, method, seed) dedup key alone can't tell them apart, so an
    # old-scheme row would be silently (and wrongly) treated as "already
    # done" for a seed value the new scheme never actually ran.
    # skipped_genint rows are exempt: that decision never depended on
    # which seed scheme was active, so an old one doesn't actually conflict.
    if mode == "feasibility":
        old_scheme_rows = [
            r for r in existing_rows
            if r.get("reason") != "skipped_genint"
            and (r.get("fp_seed") is None or r.get("gurobi_seed") != 0)
        ]
        if old_scheme_rows:
            bad_seeds = sorted({r.get("seed") for r in old_scheme_rows})
            raise SystemExit(
                f"{jsonl_path} already has {len(old_scheme_rows)} row(s) from the "
                f"pre-seed-redesign scheme (seeds={bad_seeds}; FP perturbation seed "
                "fixed at 42, Gurobi Seed varying) -- the current scheme uses --seeds "
                "as the FP perturbation seed with Gurobi Seed fixed at 0, which is a "
                "different experiment for the same nominal seed value. Use a "
                "different --out/--tag instead of mixing the two schemes in one file."
            )

    done = _load_existing_keys(jsonl_path, retry_failed=args.retry_failed)

    # Checkpoint dir (M19): one file per (instance, method, seed) -- the
    # same key run_batch()'s own resume/dedup logic already uses, so
    # parallel workers (always distinct jobs) can never collide on a path.
    checkpoint_dir = jsonl_path.parent / f"{jsonl_path.stem}_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _checkpoint_path_for(p: Path, m: str, s: int) -> Path:
        return checkpoint_dir / f"{base_name(p)}__{m}__{s}.json"

    jobs = [
        (p, m, s)
        for p in instances for m in args.methods for s in args.seeds
        if (base_name(p), m, s) not in done
    ]
    total_jobs = len(instances) * len(args.methods) * len(args.seeds)
    worst_case_hours = len(jobs) * args.time_limit / max(1, args.workers) / 3600

    print(f"mode={mode}: {len(instances)} instances x {len(args.methods)} methods x "
          f"{len(args.seeds)} seeds = {total_jobs} runs "
          f"({len(done)} already in {jsonl_path.name}, {len(jobs)} to do).")
    print(f"Worst case: ~{worst_case_hours:.2f}h with {args.workers} workers "
          f"(time_limit={args.time_limit}s/run).")
    if not jobs:
        print("Nothing to do.")
        if done:
            if write_config_sheet:
                _write_config_sheet(out_path, args, mode)
            rebuild_fn(out_path)
        return
    if not args.yes:
        resp = input("Proceed? [y/N] ")
        if resp.strip().lower() != "y":
            print("Aborted.")
            return

    t_start = time.perf_counter()
    n_done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(run_one, p, m, s, args.time_limit, args.use_gseed, mode,
                      _checkpoint_path_for(p, m, s), args.subprocess_grace_sec): (p, m, s)
            for p, m, s in jobs
        }
        for fut in as_completed(futs):
            p, m, s = futs[fut]
            result = fut.result()
            row = dict(result)
            row["instance"] = base_name(p)
            row["method"] = m
            row.setdefault("cut_mode", METHODS[m]["cut_mode"])
            row.setdefault("probe_k", METHODS[m]["probe_k"])
            row["seed"] = s
            row.setdefault("mode", mode)
            row.setdefault("git_commit", git_short_hash())
            append_jsonl(jsonl_path, row)
            n_done += 1
            t_sec = row.get("time_sec")
            t_str = f"{t_sec:.2f}s" if t_sec is not None else "n/a"
            print(f"[{n_done}/{len(jobs)}] {row['instance']} / {m} / seed={s} "
                  f"-> {row.get('reason')} ({t_str})")

    elapsed = time.perf_counter() - t_start
    print(f"Done: {n_done} runs in {elapsed:.1f}s ({elapsed / max(1, n_done):.2f}s/run avg).")

    if write_config_sheet:
        _write_config_sheet(out_path, args, mode)
    rebuild_fn(out_path)
    print(f"Wrote {out_path} (raw rows: {jsonl_path})")


def main() -> None:
    args = build_parser().parse_args()
    run_batch(args, mode=args.mode, rebuild_fn=rebuild_workbook)


if __name__ == "__main__":
    main()
