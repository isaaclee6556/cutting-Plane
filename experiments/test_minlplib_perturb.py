import os
import signal
import sys
import time
from structural_fp import feasibility_pump, FPResult
import gurobipy as gp


# Per-method wall-clock budget (seconds). run_all_benchmarks.py already caps the
# whole subprocess (all 4 methods), but that granularity means one slow method
# (typically Structural+FaceProbe on an instance with many int vars, since it
# does up to 2**face_k feasibility checks per iteration) wastes the results of
# the other 3. Guarding each call individually keeps the other methods' results
# even when one of them times out. Override with the FP_METHOD_TIMEOUT env var.
#
# Known limitation: SIGALRM only interrupts between Python bytecode
# instructions, so it can't fire while execution is inside a single Gurobi
# C call (e.g. one long optimize()) -- the alarm is still pending and raises
# _MethodTimeout as soon as that call returns, but a single slow LP solve can
# overrun PER_METHOD_TIMEOUT before that happens. A tighter bound would need
# Gurobi's own per-model TimeLimit param threaded through feasibility_pump()
# (not currently exposed) in addition to this outer guard.
PER_METHOD_TIMEOUT = int(os.environ.get("FP_METHOD_TIMEOUT", "120"))


class _MethodTimeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise _MethodTimeout()


def run_with_timeout(label, **kwargs):
    """Run feasibility_pump(model, **kwargs) under a per-call wall-clock budget.
    On timeout, returns an FPResult(reason="timeout") instead of raising, so the
    rest of the comparison (and the other methods) still complete."""
    t0 = time.perf_counter()
    if hasattr(signal, "SIGALRM"):
        old_handler = signal.signal(signal.SIGALRM, _on_alarm)
        signal.alarm(PER_METHOD_TIMEOUT)
    try:
        res = feasibility_pump(model, **kwargs)
    except _MethodTimeout:
        elapsed = time.perf_counter() - t0
        print(f"  !! {label} exceeded {PER_METHOD_TIMEOUT}s, marked as timeout")
        res = FPResult(False, None, -1, "timeout")
    finally:
        if hasattr(signal, "SIGALRM"):
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
    elapsed = time.perf_counter() - t0
    return res, elapsed

# 1. Load the instance file directly using Gurobi
# (gurobipy.read handles both .mps and .lp formats seamlessly)
# CLI usage: python experiments/test_minlplib_perturb.py [instance_path] [sheet_name] [instance_type]
# When an instance_path is given (e.g. by run_all_benchmarks.py --perturb), results are
# also appended to the Excel log; with no args it just prints, as before.
instance_path = sys.argv[1] if len(sys.argv) > 1 else \
    "/Users/isaac/Desktop/research_cutting_plane/experiments/binary_instances/2club200v15p5scn.mps.gz" 
model = gp.read(instance_path)

# 2. All four variants share the exact same perturbation settings, so the
#    only difference between runs is which cuts are added each iteration.
COMMON = dict(
    max_iter=5000,
    max_perturbations=100,
    perturb_scale=1.5,
    random_seed=42,
    verbose=False,   # set True to print per-iteration z vectors (very long on big instances)
)
FACE_K = 3   # face_k for the Structural+FaceProbe+Perturb run (use_face_probe)

print("--- Plain FP + Perturbation ---")
res_plain, time_plain = run_with_timeout("Plain+Perturb", **COMMON)

if len(sys.argv) > 4 and sys.argv[4] == "plain_only":
    from results_logger import log_results
    instance_name = os.path.basename(instance_path)
    for ext in (".mps.gz", ".mps", ".lp.gz", ".lp"):
        if instance_name.endswith(ext):
            instance_name = instance_name[: -len(ext)]
            break
    log_results(instance_name, sys.argv[3], [
        {"method": "Plain+Perturb", "iterations": res_plain.iterations, "cuts_added": 0,
         "perturbations": res_plain.perturbations, "reason": res_plain.reason, "time_sec": time_plain},
    ], sheet_name=sys.argv[2])
    sys.exit(0)

print("\n--- No-Good Cuts + Perturbation ---")
res_no_good, time_no_good = run_with_timeout("No-Good+Perturb", use_no_good_cuts=True, **COMMON)

print("\n--- Structural Cuts + Perturbation ---")
res_cuts, time_cuts = run_with_timeout(
    "Structural+Perturb",
    use_structural_cuts=True,
    **COMMON,
)

print("\n--- Structural Cuts + Face Probe + Perturbation ---")
res_face, time_face = run_with_timeout(
    "Structural+FaceProbe+Perturb",
    use_structural_cuts=True,
    use_face_probe=True,
    face_k=FACE_K,
    **COMMON,
)

def fmt_cuts(res):
    if not res.cuts_by_type:
        s = "none"
    else:
        s = ", ".join(f"{name.replace('Cut', '')}={n}" for name, n in sorted(res.cuts_by_type.items()))
    if getattr(res, "face_probe_cuts", 0):
        s += f" [face_probe={res.face_probe_cuts}]"
    return s


# 3. Print out the final comparison summary
print("\n=== Benchmark Summary (all with perturbation) ===")
print(f"Plain+Perturb                | Iterations: {res_plain.iterations}, Reason: {res_plain.reason}, Perturbations: {res_plain.perturbations}")
print(f"No-Good+Perturb              | Iterations: {res_no_good.iterations}, Reason: {res_no_good.reason}, Cuts Added: {res_no_good.cuts_added}, Perturbations: {res_no_good.perturbations}")
print(f"Structural+Perturb           | Iterations: {res_cuts.iterations}, Reason: {res_cuts.reason}, Cuts Added: {res_cuts.cuts_added}, Perturbations: {res_cuts.perturbations}")
print(f"Structural+FaceProbe+Perturb | Iterations: {res_face.iterations}, Reason: {res_face.reason}, Cuts Added: {res_face.cuts_added}, Perturbations: {res_face.perturbations}")

print("\n=== Cuts added by type ===")
print(f"No-Good              | {fmt_cuts(res_no_good)}")
print(f"Structural           | {fmt_cuts(res_cuts)}")
print(f"Structural+FaceProbe | {fmt_cuts(res_face)}")

# 4. Append to the Excel log when driven with an explicit instance path
if len(sys.argv) > 1:
    from results_logger import log_results, PERTURB_SHEET
    from instance_info import classify_type

    instance_name = os.path.basename(instance_path)
    for ext in (".mps.gz", ".mps", ".lp.gz", ".lp"):
        if instance_name.endswith(ext):
            instance_name = instance_name[: -len(ext)]
            break
    sheet_name = sys.argv[2] if len(sys.argv) > 2 else PERTURB_SHEET
    instance_type = sys.argv[3] if len(sys.argv) > 3 else classify_type(model)

    def row(method, res, secs, with_cuts):
        r = {"method": method, "iterations": res.iterations, "cuts_added": res.cuts_added,
             "perturbations": res.perturbations, "reason": res.reason, "time_sec": secs}
        if with_cuts and res.cuts_by_type:
            r["note"] = "cut types: " + fmt_cuts(res)
        return r

    log_results(instance_name, instance_type, [
        row("Plain+Perturb", res_plain, time_plain, False),
        row("No-Good+Perturb", res_no_good, time_no_good, True),
        row("Structural+Perturb", res_cuts, time_cuts, True),
        row("Structural+FaceProbe+Perturb", res_face, time_face, True),
    ], sheet_name=sheet_name)
