"""Tests for the plain feasibility pump (Milestone 4)."""
import pytest
import gurobipy as gp
from gurobipy import GRB

from structural_fp.fp_loop import feasibility_pump, FPResult, _solve_status_kind
from structural_fp.io import (
    make_simple_binary_milp,
    make_covering_milp,
    make_infeasible_lp_milp,
    make_fractional_cycle_milp,
    make_random_covering_milp,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _check_covering(sol: dict[str, int], pairs: list[tuple[str, str]]) -> bool:
    return all(sol[a] + sol[b] >= 1 for a, b in pairs)


# ---------------------------------------------------------------------------
# Simple binary MILP (4 vars, 2 covering constraints)
# ---------------------------------------------------------------------------

class TestSimpleBinary:
    def setup_method(self):
        self.model = make_simple_binary_milp()

    def test_finds_feasible(self):
        res = feasibility_pump(self.model)
        assert res.feasible

    def test_reason_is_feasible(self):
        res = feasibility_pump(self.model)
        assert res.reason == "feasible"

    def test_solution_is_dict(self):
        res = feasibility_pump(self.model)
        assert isinstance(res.solution, dict)

    def test_solution_keys(self):
        res = feasibility_pump(self.model)
        assert set(res.solution.keys()) == {"x0", "x1", "x2", "x3"}

    def test_solution_is_binary(self):
        res = feasibility_pump(self.model)
        assert all(v in (0, 1) for v in res.solution.values())

    def test_solution_satisfies_c0(self):
        res = feasibility_pump(self.model)
        sol = res.solution
        assert sol["x0"] + sol["x1"] >= 1

    def test_solution_satisfies_c1(self):
        res = feasibility_pump(self.model)
        sol = res.solution
        assert sol["x2"] + sol["x3"] >= 1

    def test_iterations_at_least_1(self):
        res = feasibility_pump(self.model)
        assert res.iterations >= 1

    def test_history_is_list(self):
        res = feasibility_pump(self.model)
        assert isinstance(res.history, list)


# ---------------------------------------------------------------------------
# Set covering MILP (variable sizes)
# ---------------------------------------------------------------------------

class TestCoveringMilp:
    def test_6var_feasible(self):
        res = feasibility_pump(make_covering_milp(n=6))
        assert res.feasible

    def test_8var_feasible(self):
        res = feasibility_pump(make_covering_milp(n=8))
        assert res.feasible

    def test_6var_solution_binary(self):
        res = feasibility_pump(make_covering_milp(n=6))
        assert all(v in (0, 1) for v in res.solution.values())

    def test_6var_satisfies_constraints(self):
        n = 6
        res = feasibility_pump(make_covering_milp(n=n))
        sol = res.solution
        for k in range(n // 2):
            assert sol[f"x{2*k}"] + sol[f"x{2*k+1}"] >= 1

    def test_8var_satisfies_constraints(self):
        n = 8
        res = feasibility_pump(make_covering_milp(n=n))
        sol = res.solution
        for k in range(n // 2):
            assert sol[f"x{2*k}"] + sol[f"x{2*k+1}"] >= 1


# ---------------------------------------------------------------------------
# LP-infeasible instance
# ---------------------------------------------------------------------------

class TestInfeasibleLP:
    def test_not_feasible(self):
        res = feasibility_pump(make_infeasible_lp_milp())
        assert not res.feasible

    def test_reason_lp_infeasible(self):
        res = feasibility_pump(make_infeasible_lp_milp())
        assert res.reason == "lp_infeasible"

    def test_solution_is_none(self):
        res = feasibility_pump(make_infeasible_lp_milp())
        assert res.solution is None

    def test_iterations_zero(self):
        res = feasibility_pump(make_infeasible_lp_milp())
        assert res.iterations == 0


# ---------------------------------------------------------------------------
# Cycle detection
# ---------------------------------------------------------------------------

class TestCycleDetection:
    def test_cycle_terminates(self):
        # x0+x1=0.5 has no binary solution; FP must detect a cycle.
        res = feasibility_pump(make_fractional_cycle_milp(), max_iter=20)
        assert not res.feasible
        assert res.reason == "cycle"

    def test_cycle_within_max_iter(self):
        res = feasibility_pump(make_fractional_cycle_milp(), max_iter=20)
        assert res.iterations <= 20

    def test_history_nonempty_on_cycle(self):
        res = feasibility_pump(make_fractional_cycle_milp(), max_iter=20)
        assert len(res.history) >= 1


# ---------------------------------------------------------------------------
# max_iter respected
# ---------------------------------------------------------------------------

class TestMaxIter:
    def test_max_iter_1_terminates(self):
        res = feasibility_pump(make_covering_milp(n=10), max_iter=1)
        assert res.iterations <= 1

    def test_max_iter_returns_max_iter_reason_if_no_early_exit(self):
        # With max_iter=1, either feasible (if LP gives integral solution) or max_iter
        res = feasibility_pump(make_covering_milp(n=10), max_iter=1)
        assert res.reason in ("feasible", "max_iter", "cycle")

    def test_max_iter_2_terminates(self):
        res = feasibility_pump(make_covering_milp(n=10), max_iter=2)
        assert res.iterations <= 2


# ---------------------------------------------------------------------------
# Integer variable auto-detection
# ---------------------------------------------------------------------------

class TestIntVarDetection:
    def test_autodetect_finds_solution(self):
        res = feasibility_pump(make_simple_binary_milp(), int_vars=None)
        assert res.feasible

    def test_explicit_int_vars_matches_autodetect(self):
        model = make_simple_binary_milp()
        res1 = feasibility_pump(model, int_vars=None)
        res2 = feasibility_pump(model, int_vars=["x0", "x1", "x2", "x3"])
        assert res1.feasible == res2.feasible

    def test_subset_int_vars(self):
        # Treat only x0, x1 as integer; x2, x3 relaxed.
        # Covering LP with x2,x3 continuous -> always feasible.
        model = make_simple_binary_milp()
        res = feasibility_pump(model, int_vars=["x0", "x1"])
        assert res.feasible
        # x0+x1 rounded to satisfy c0
        sol = res.solution
        assert set(sol.keys()) == {"x0", "x1"}


# ---------------------------------------------------------------------------
# FPResult type and structure
# ---------------------------------------------------------------------------

class TestFPResult:
    def test_result_is_fpresult(self):
        res = feasibility_pump(make_simple_binary_milp())
        assert isinstance(res, FPResult)

    def test_feasible_is_bool(self):
        res = feasibility_pump(make_simple_binary_milp())
        assert isinstance(res.feasible, bool)

    def test_iterations_is_int(self):
        res = feasibility_pump(make_simple_binary_milp())
        assert isinstance(res.iterations, int)

    def test_reason_is_str(self):
        res = feasibility_pump(make_simple_binary_milp())
        assert isinstance(res.reason, str)

    def test_history_is_list_of_tuples(self):
        res = feasibility_pump(make_simple_binary_milp())
        assert all(isinstance(h, tuple) for h in res.history)

    def test_infeasible_solution_is_none(self):
        res = feasibility_pump(make_infeasible_lp_milp())
        assert res.solution is None


# ---------------------------------------------------------------------------
# _FeasChecker must judge feasibility on the original constraints alone
# ---------------------------------------------------------------------------

class TestFeasCheckerUnboundedObjective:
    """
    model.relax() keeps the model's original objective. If _FeasChecker
    doesn't zero it out, fixing the integer variables can still leave a
    continuous variable unbounded in the objective's favorable direction,
    so optimize() reports Status=UNBOUNDED (not OPTIMAL) even though the
    original *constraints* (ignoring the objective) are clearly satisfied
    -- is_feasible() would wrongly return False for a genuinely feasible z.
    """

    def test_feasible_point_not_reported_infeasible_when_objective_unbounded(self):
        model = gp.Model()
        model.setParam("OutputFlag", 0)
        x = model.addVar(vtype=GRB.BINARY, name="x")
        y = model.addVar(vtype=GRB.CONTINUOUS, lb=0.0, name="y")  # no upper bound
        model.addConstr(x + y >= 1)
        # Unbounded as y -> inf, regardless of x's fixed value.
        model.setObjective(-y, GRB.MINIMIZE)
        model.update()

        from structural_fp.fp_loop import _FeasChecker
        checker = _FeasChecker(model, ["x"])
        assert checker.is_feasible({"x": 1})  # x=1, y=0 satisfies x+y>=1
        assert checker.is_feasible({"x": 0})  # x=0, y>=1 (e.g. y=1) also satisfies it


# ---------------------------------------------------------------------------
# gurobi_seed (M13): reproducibility, no effect on the perturbation RNG
# ---------------------------------------------------------------------------

class TestGurobiSeed:
    def test_same_seed_twice_is_fully_reproducible(self):
        kwargs = dict(
            mode="optimality", use_structural_cuts=True, use_face_probe=True, face_k=3,
            max_iter=300, max_perturbations=20, perturb_scale=0.5,
            random_seed=42, gurobi_seed=7,
        )
        a = feasibility_pump(make_random_covering_milp(n=18, m=12, seed=5), **kwargs)
        b = feasibility_pump(make_random_covering_milp(n=18, m=12, seed=5), **kwargs)
        assert (a.reason, a.iterations, a.best_obj, a.bound, a.perturbations, a.cuts_added) == \
               (b.reason, b.iterations, b.best_obj, b.bound, b.perturbations, b.cuts_added)

    def test_none_leaves_gurobi_seed_param_untouched(self):
        # Just needs to not raise / not change behavior vs. not passing it.
        kwargs = dict(max_iter=50, random_seed=0)
        a = feasibility_pump(make_covering_milp(n=8), **kwargs)
        b = feasibility_pump(make_covering_milp(n=8), gurobi_seed=None, **kwargs)
        assert (a.feasible, a.iterations, a.reason) == (b.feasible, b.iterations, b.reason)


# ---------------------------------------------------------------------------
# M19: checkpoint_fn hook + finer-grained intra-iteration time_limit checks
# ---------------------------------------------------------------------------

class TestCheckpointFn:
    """checkpoint_fn is a pure side-channel -- it must never change what
    feasibility_pump() itself computes or returns, whether or not it's
    given."""

    def _kwargs(self):
        return dict(
            mode="optimality", use_structural_cuts=True, use_face_probe=True, face_k=3,
            max_iter=200, max_perturbations=10, perturb_scale=0.5, random_seed=3,
        )

    def test_not_given_is_a_true_no_op(self):
        a = feasibility_pump(make_random_covering_milp(n=16, m=10, seed=2), **self._kwargs())
        b = feasibility_pump(make_random_covering_milp(n=16, m=10, seed=2),
                              checkpoint_fn=lambda snap: None, **self._kwargs())
        assert (a.reason, a.iterations, a.best_obj, a.bound, a.perturbations, a.cuts_added) == \
               (b.reason, b.iterations, b.best_obj, b.bound, b.perturbations, b.cuts_added)

    def test_called_with_a_progress_snapshot_during_a_normal_run(self):
        snapshots = []
        res = feasibility_pump(
            make_random_covering_milp(n=16, m=10, seed=2),
            checkpoint_fn=snapshots.append, **self._kwargs(),
        )
        assert snapshots  # called at least once
        last = snapshots[-1]
        for field in ("iterations", "cuts_added", "perturbations", "cuts_by_type",
                      "time_sec", "time_pump_sec", "best_obj", "bound"):
            assert field in last
        # Every reported iteration count is monotonically non-decreasing and
        # never exceeds the final result's own count.
        iters = [s["iterations"] for s in snapshots]
        assert iters == sorted(iters)
        assert iters[-1] <= res.iterations

    def test_checkpoint_fn_feasibility_mode_snapshot_shape(self):
        snapshots = []
        feasibility_pump(
            make_covering_milp(n=8), max_iter=50, random_seed=0,
            checkpoint_fn=snapshots.append,
        )
        assert snapshots
        assert "iterations" in snapshots[0]
        assert "cuts_by_type" in snapshots[0]


class TestFinerGrainedTimeLimit:
    """
    M19: elapsed >= time_limit is now also checked *within* an iteration
    (before/within the face-probe corner loop, before/within inserting
    probed corners into idx, before structural cut detection, within the
    cut-insertion loop) -- not just once at the top of the iteration loop.
    Confirmed root cause (this session's own profiling, see CLAUDE.md M19):
    on a large instance a single iteration's face-probe/detect/prune work
    could by itself run for hundreds of seconds past time_limit with none of
    these checks. Here, instead of a slow real instance, _FeasChecker.evaluate
    is monkeypatched to burn real wall-clock time per corner so the same
    code path is exercised deterministically and fast.
    """

    def test_bails_mid_face_probe_without_checking_every_corner(self, monkeypatch):
        import time as time_mod
        from structural_fp.fp_loop import _FeasChecker

        calls = {"n": 0}
        real_evaluate = _FeasChecker.evaluate

        def slow_evaluate(self, z_dict):
            calls["n"] += 1
            time_mod.sleep(0.08)
            return real_evaluate(self, z_dict)

        monkeypatch.setattr(_FeasChecker, "evaluate", slow_evaluate)

        res = feasibility_pump(
            make_random_covering_milp(n=14, m=9, seed=4),
            mode="optimality", use_structural_cuts=True, use_face_probe=True, face_k=3,
            max_iter=200, random_seed=1, time_limit=0.1,
        )
        assert res.reason == "time_limit"
        # A full face probe at face_k=3 evaluates up to 2**3=8 corners per
        # iteration; bailing out partway through means strictly fewer
        # *evaluate* calls happened than a from-scratch full sweep would need.
        assert calls["n"] < 8
        # time_sec must reflect real elapsed time, never stay at 0 just
        # because the configured time_limit was small (Bug 2b).
        assert res.time_sec > 0.0

    def test_sufficient_time_budget_is_unaffected_by_the_new_checks(self):
        # Same instance/method, generous time_limit -- must reach a normal
        # (non-time_limit) outcome, proving the new checks are inert when
        # time is not actually exhausted.
        res = feasibility_pump(
            make_random_covering_milp(n=14, m=9, seed=4),
            mode="optimality", use_structural_cuts=True, use_face_probe=True, face_k=3,
            max_iter=200, random_seed=1, time_limit=60.0,
        )
        assert res.reason != "time_limit"

    def test_mid_iteration_bail_reports_last_fully_visited_iteration(self, monkeypatch):
        """iterations on a time_limit bail must count only iterations whose
        own z was actually visited -- matching every other post-visit return
        path in the same function (all of which use k+1), never a partially
        probed/cut iteration counted as extra."""
        import time as time_mod
        from structural_fp.fp_loop import _FeasChecker

        real_evaluate = _FeasChecker.evaluate

        def slow_evaluate(self, z_dict):
            time_mod.sleep(0.08)
            return real_evaluate(self, z_dict)

        monkeypatch.setattr(_FeasChecker, "evaluate", slow_evaluate)

        res = feasibility_pump(
            make_random_covering_milp(n=14, m=9, seed=4),
            mode="optimality", use_structural_cuts=True, use_face_probe=True, face_k=3,
            max_iter=200, random_seed=1, time_limit=0.1,
        )
        assert res.reason == "time_limit"
        assert len(res.history) == res.iterations


# ---------------------------------------------------------------------------
# M19 (post-ship review): feasibility mode's normal per-iteration projection
# LP (Step 6's "else" branch, mode != "optimality") was missing
# _apply_time_limit() before its own relax.optimize() call -- every other
# optimize() call site on `relax` applies the shrinking remaining-time
# TimeLimit, but this one reused whatever TimeLimit Gurobi was last told
# (close to the *original* full time_limit, set once before the loop even
# starts), silently reverting to a stale, far-too-generous budget on every
# ordinary (non-cycle) iteration. This is a plausible, mode-independent
# explanation for why even "Plain" (no face-probe, no structural cuts --
# cut_mode="none", probe_k=0, which never touches any of the M19 face-probe/
# detect/insert checks added earlier) hit the external subprocess kill on
# bab3/scpm1 in the PACE run: Plain's *only* per-iteration relax solve is
# exactly this branch.
# ---------------------------------------------------------------------------

class TestFeasibilityProjectionLPTimeLimit:
    def test_apply_time_limit_called_on_every_relax_optimize_in_plain_feasibility(self, monkeypatch):
        """Reproduces the missing call: without the fix, _apply_time_limit
        is invoked once (the initial solve) while relax.optimize() is
        invoked on every iteration -- the counts diverge. With the fix,
        every optimize() call on feasibility_pump's own `relax` object is
        immediately preceded by exactly one _apply_time_limit() call on
        that same object, so the per-object counts must match 1:1.
        (Patches gp.Model.optimize/_apply_time_limit at the class/module
        level -- gurobipy.Model's custom __setattr__ routes unknown
        instance-attribute assignment through its C attribute system, so
        per-instance monkeypatching of a bound method isn't possible here.)
        """
        import gurobipy as gp_mod
        import structural_fp.fp_loop as fp_loop_mod

        model = make_fractional_cycle_milp()
        relax_id_holder = {}
        real_relax_method = gp_mod.Model.relax

        def spying_relax(self, *a, **kw):
            r = real_relax_method(self, *a, **kw)
            # feasibility_pump's own `relax` is created first, before the
            # checker's internal (separate) one -- only record the first.
            if self is model:
                relax_id_holder.setdefault("id", id(r))
            return r
        monkeypatch.setattr(gp_mod.Model, "relax", spying_relax)

        apply_calls = {"relax": 0}
        real_apply = fp_loop_mod._apply_time_limit

        def spy_apply(m, time_limit, elapsed):
            if id(m) == relax_id_holder.get("id"):
                apply_calls["relax"] += 1
            return real_apply(m, time_limit, elapsed)
        monkeypatch.setattr(fp_loop_mod, "_apply_time_limit", spy_apply)

        optimize_calls = {"relax": 0}
        real_optimize = gp_mod.Model.optimize

        def spy_optimize(self, *a, **kw):
            if id(self) == relax_id_holder.get("id"):
                optimize_calls["relax"] += 1
            return real_optimize(self, *a, **kw)
        monkeypatch.setattr(gp_mod.Model, "optimize", spy_optimize)

        res = feasibility_pump(model, max_iter=20, time_limit=100.0)
        assert res.reason == "cycle"  # this instance cycles by construction
        assert optimize_calls["relax"] >= 2  # at least 2 non-cycle iterations happened
        assert apply_calls["relax"] == optimize_calls["relax"]

    def test_mid_run_time_limit_status_not_misreported_as_lp_infeasible(self, monkeypatch):
        """Item 2: a LP solve whose status is genuinely TIME_LIMIT must be
        reported as reason="time_limit", never as reason="lp_infeasible" --
        the latter asserts a proof that was never actually established.
        Forces the *second* call to _solve_status_kind specifically on
        feasibility_pump's own `relax` object (identified by object
        identity, to not accidentally catch _FeasChecker's unrelated
        internal lp, which also calls _solve_status_kind on every
        checker.is_feasible()) to report TIME_LIMIT, deterministically,
        without racing real wall-clock timing."""
        import gurobipy as gp_mod
        import structural_fp.fp_loop as fp_loop_mod

        model = make_fractional_cycle_milp()
        relax_id_holder = {}
        real_relax_method = gp_mod.Model.relax

        def spying_relax(self, *a, **kw):
            r = real_relax_method(self, *a, **kw)
            if self is model:
                relax_id_holder.setdefault("id", id(r))
            return r
        monkeypatch.setattr(gp_mod.Model, "relax", spying_relax)

        real_kind = fp_loop_mod._solve_status_kind
        state = {"n": 0}

        def fake_kind(m):
            if id(m) == relax_id_holder.get("id"):
                state["n"] += 1
                if state["n"] == 2:  # kind0 is call 1; this is Step 6's kind3
                    return "time_limit"
            return real_kind(m)
        monkeypatch.setattr(fp_loop_mod, "_solve_status_kind", fake_kind)

        res = feasibility_pump(model, max_iter=20, time_limit=100.0)
        assert res.reason == "time_limit"
        assert res.reason != "lp_infeasible"

    def test_initial_solve_unbounded_or_numerical_not_misreported_as_lp_infeasible(self, monkeypatch):
        """Same class of bug, on the very first (pre-loop) relax solve in
        feasibility mode: an UNBOUNDED or otherwise-ambiguous status must
        not be reported as "lp_infeasible" either -- unlike optimality
        mode, feasibility mode's initial-solve branch funneled every
        non-optimal, non-time_limit kind0 into "lp_infeasible" regardless
        of which status it actually was."""
        import structural_fp.fp_loop as fp_loop_mod

        monkeypatch.setattr(fp_loop_mod, "_solve_status_kind", lambda m: "unbounded")
        res = feasibility_pump(make_simple_binary_milp(), max_iter=20)
        assert res.reason == "unbounded_relaxation"

        monkeypatch.setattr(fp_loop_mod, "_solve_status_kind", lambda m: "other")
        res2 = feasibility_pump(make_simple_binary_milp(), max_iter=20)
        assert res2.reason == "numerical"


class TestPerturbationLPStatusClassification:
    """Second-review-round item 4: the perturbed-objective re-solve (Step 4,
    cycle-breaking) in feasibility mode had the same class of bug as the
    Step 6/initial-LP branches above -- any non-optimal, non-time_limit
    status (UNBOUNDED/NUMERIC/INTERRUPTED/...) was reported as
    reason="lp_infeasible" regardless of whether it was actually proven
    infeasible."""

    def test_ambiguous_status_after_perturbation_not_misreported_as_lp_infeasible(self, monkeypatch):
        import structural_fp.fp_loop as fp_loop_mod

        real_set_pert = fp_loop_mod._set_perturbed_objective
        real_status_kind = fp_loop_mod._solve_status_kind
        armed = {"v": False}

        def fake_set_pert(*a, **kw):
            armed["v"] = True
            return real_set_pert(*a, **kw)

        def fake_status_kind(m):
            if armed["v"]:
                armed["v"] = False
                return "other"
            return real_status_kind(m)

        monkeypatch.setattr(fp_loop_mod, "_set_perturbed_objective", fake_set_pert)
        monkeypatch.setattr(fp_loop_mod, "_solve_status_kind", fake_status_kind)

        res = feasibility_pump(
            make_random_covering_milp(n=16, m=8, seed=2), max_iter=200,
            use_no_good_cuts=True, max_perturbations=10, perturb_scale=0.5, random_seed=0,
        )
        assert res.reason == "numerical"
        assert res.reason != "lp_infeasible"

    def test_genuine_infeasible_after_perturbation_still_reported_as_lp_infeasible(self, monkeypatch):
        """The fix must not weaken the genuine-infeasibility case -- only
        reclassify the ambiguous ones."""
        import structural_fp.fp_loop as fp_loop_mod

        real_set_pert = fp_loop_mod._set_perturbed_objective
        real_status_kind = fp_loop_mod._solve_status_kind
        armed = {"v": False}

        def fake_set_pert(*a, **kw):
            armed["v"] = True
            return real_set_pert(*a, **kw)

        def fake_status_kind(m):
            if armed["v"]:
                armed["v"] = False
                return "infeasible"
            return real_status_kind(m)

        monkeypatch.setattr(fp_loop_mod, "_set_perturbed_objective", fake_set_pert)
        monkeypatch.setattr(fp_loop_mod, "_solve_status_kind", fake_status_kind)

        res = feasibility_pump(
            make_random_covering_milp(n=16, m=8, seed=2), max_iter=200,
            use_no_good_cuts=True, max_perturbations=10, perturb_scale=0.5, random_seed=0,
        )
        assert res.reason == "lp_infeasible"


class TestInfOrUnbdResolve:
    """Second-review-round item 5: _solve_status_kind's INF_OR_UNBD re-solve
    must (a) respect the overall time budget (recompute remaining time from
    the model's own Runtime rather than reusing the stale pre-solve
    TimeLimit) and (b) not recurse forever if Gurobi somehow still returns
    INF_OR_UNBD after DualReductions=0."""

    def test_remaining_time_limit_shrinks_by_first_solve_runtime(self):
        m = gp.Model()
        m.setParam("OutputFlag", 0)
        x = m.addVar(lb=0, ub=GRB.INFINITY)
        y = m.addVar(lb=0, ub=GRB.INFINITY)
        m.addConstr(x - y == 1)
        m.addConstr(x - y == 2)  # contradictory -> classic INF_OR_UNBD trigger
        m.setObjective(x, GRB.MAXIMIZE)
        m.setParam("TimeLimit", 37.0)
        m.optimize()
        assert m.Status == GRB.INF_OR_UNBD
        kind = _solve_status_kind(m)
        assert kind == "infeasible"
        assert m.Params.TimeLimit < 37.0  # shrunk by the first solve's own Runtime

    def test_repeated_inf_or_unbd_does_not_recurse_forever(self):
        class FakeParams:
            TimeLimit = 100.0

        class FakeModel:
            def __init__(self):
                self.Status = GRB.INF_OR_UNBD
                self.Params = FakeParams()
                self.Runtime = 1.0
                self.optimize_calls = 0

            def setParam(self, name, val):
                if name == "TimeLimit":
                    self.Params.TimeLimit = val

            def optimize(self):
                self.optimize_calls += 1
                self.Status = GRB.INF_OR_UNBD  # pathological: never resolves

        m = FakeModel()
        kind = _solve_status_kind(m)
        assert kind == "other"
        assert m.optimize_calls == 1  # exactly one retry, not unbounded recursion


# ---------------------------------------------------------------------------
# M19 (post-ship review item 3): checkpoint cut-count invariant
# ---------------------------------------------------------------------------

class TestCheckpointCutCountInvariant:
    """cuts_added (total_cuts) must equal sum(cuts_by_type.values()) in
    *every* checkpoint snapshot, not just in the final FPResult -- the
    structural cut-insertion loop used to checkpoint before updating
    total_cuts for the cut about to be processed, while cuts_by_type for
    the *previous* cut in the same loop was already updated, so a
    snapshot taken mid-loop could see cuts_by_type's sum one ahead of
    total_cuts. Reproduces the exact kind of model the external review
    used (6 binary vars, sum(x)=3.5 -- infeasible, so it cycles and churns
    through many structural-cut iterations) and asserts the invariant on
    every single checkpoint, not just the final result."""

    def test_invariant_holds_on_every_checkpoint_snapshot(self):
        m = gp.Model()
        m.setParam("OutputFlag", 0)
        xs = [m.addVar(vtype=GRB.BINARY, name=f"x{i}") for i in range(6)]
        m.addConstr(gp.quicksum(xs) == 3.5)
        m.setObjective(0)
        m.update()

        snapshots = []
        feasibility_pump(
            m, use_structural_cuts=True, max_iter=100, random_seed=42,
            max_perturbations=100, checkpoint_fn=snapshots.append,
        )
        assert snapshots  # must have actually exercised the checkpoint path
        bad = [s for s in snapshots if s["cuts_added"] != sum(s["cuts_by_type"].values())]
        assert not bad, f"invariant violated in {len(bad)}/{len(snapshots)} snapshots: {bad[:3]}"

    def test_invariant_also_holds_for_face_probe_and_nogood_cuts(self):
        m = gp.Model()
        m.setParam("OutputFlag", 0)
        xs = [m.addVar(vtype=GRB.BINARY, name=f"x{i}") for i in range(8)]
        m.addConstr(gp.quicksum(xs) == 3.5)
        m.setObjective(0)
        m.update()

        snapshots = []
        feasibility_pump(
            m, use_structural_cuts=True, use_face_probe=True, face_k=3,
            max_iter=100, random_seed=1, max_perturbations=50,
            checkpoint_fn=snapshots.append,
        )
        assert snapshots
        bad = [s for s in snapshots if s["cuts_added"] != sum(s["cuts_by_type"].values())]
        assert not bad, f"invariant violated in {len(bad)}/{len(snapshots)} snapshots: {bad[:3]}"


class TestCheckpointInProgressTiming:
    """Post-ship review item 4: a mid-face-probe checkpoint's
    time_face_probe_sec used to stay frozen at whatever it was before the
    *current* face-probe call started (the real `t_face_probe +=` only
    happens once, after the whole per-combo loop finishes) even as real
    time kept passing corner by corner -- only time_sec (always live)
    reflected the in-progress work. Injects a real, measurable delay per
    checker call so consecutive mid-loop snapshots must show increasing
    time_face_probe_sec if (and only if) the in-progress adjustment is
    applied."""

    def test_time_face_probe_sec_increases_across_corners_within_one_probe_call(self, monkeypatch):
        import time as time_mod
        from structural_fp.fp_loop import _FeasChecker

        real_is_feasible = _FeasChecker.is_feasible

        def slow_is_feasible(self, z_dict):
            time_mod.sleep(0.03)
            return real_is_feasible(self, z_dict)
        monkeypatch.setattr(_FeasChecker, "is_feasible", slow_is_feasible)

        snapshots = []
        feasibility_pump(
            make_random_covering_milp(n=20, m=12, seed=3),
            use_structural_cuts=True, use_face_probe=True, face_k=3,
            max_iter=5, random_seed=0, checkpoint_fn=snapshots.append,
        )
        # Group snapshots by `iterations` (k+1) -- the top-of-loop checkpoint
        # contributes exactly one per k, while the face-probe per-combo loop
        # contributes one per corner actually checked, all at the same
        # `iterations` value -- so the largest group is the face-probe one.
        from collections import Counter
        counts = Counter(s["iterations"] for s in snapshots)
        probe_iter, n = counts.most_common(1)[0]
        assert n >= 3, f"test needs face_k=3 to actually probe multiple corners, got {counts}"
        same_iter = [s for s in snapshots if s["iterations"] == probe_iter]
        values = [s["time_face_probe_sec"] for s in same_iter]
        assert values == sorted(values), (
            "time_face_probe_sec must not stay flat across corners within the same "
            f"face-probe call: {values}"
        )
        assert values[-1] - values[0] > 0.02  # real sleep-induced delay must show up
