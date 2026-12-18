"""
Regression tests for the "face probe ignores a variable's own original
bounds" bug (external-review item 3, 2026-12-18).

_FeasChecker used to fix a candidate value via `v.LB = v.UB = val`
unconditionally. Gurobi bounds are freely mutable, so if `val` fell outside
the variable's *original* [LB, UB] (e.g. a variable hard-fixed to 0 in the
input model), this didn't tighten the model -- it silently *loosened* that
bound away, and the checker could report a truly-infeasible assignment as
feasible. The main pump loop's own z (rounded from `relax`'s own solution,
which already respects these bounds) can never trigger this; face probe's
direct bit-flips can, since they don't otherwise know per-variable bounds.
"""
import gurobipy as gp
from gurobipy import GRB

from structural_fp.fp_loop import feasibility_pump, _FeasChecker


def _fixed_x_model():
    """x is hard-fixed to 0 (bounds, not a general row); y is free binary,
    constrained so the only truly feasible point is x=0, y=1."""
    m = gp.Model()
    m.setParam("OutputFlag", 0)
    x = m.addVar(vtype=GRB.BINARY, name="x")
    y = m.addVar(vtype=GRB.BINARY, name="y")
    x.LB = x.UB = 0.0
    m.addConstr(x + y >= 1)
    m.setObjective(-x - y, GRB.MINIMIZE)  # true optimum: x=0, y=1, obj=-1
    m.update()
    return m


class TestFeasCheckerRespectsOriginalBounds:
    def test_is_feasible_rejects_value_outside_original_bounds(self):
        m = gp.Model()
        m.setParam("OutputFlag", 0)
        x = m.addVar(vtype=GRB.BINARY, name="x")
        x.LB = x.UB = 0.0
        m.setObjective(-x, GRB.MINIMIZE)
        m.update()
        chk = _FeasChecker(m, ["x"])
        assert chk.is_feasible({"x": 1}) is False
        assert chk.is_feasible({"x": 0}) is True

    def test_evaluate_rejects_value_outside_original_bounds(self):
        m = gp.Model()
        m.setParam("OutputFlag", 0)
        x = m.addVar(vtype=GRB.BINARY, name="x")
        x.LB = x.UB = 0.0
        m.setObjective(-x, GRB.MINIMIZE)
        m.update()
        chk = _FeasChecker(m, ["x"])
        status, obj, sol = chk.evaluate({"x": 1})
        assert status == "infeasible"
        assert obj is None and sol is None
        status0, obj0, sol0 = chk.evaluate({"x": 0})
        assert status0 == "feasible"
        assert obj0 == 0.0


class TestFaceProbeRespectsOriginalBounds:
    def test_optimality_mode_does_not_prove_a_bound_violating_optimum(self):
        res = feasibility_pump(
            _fixed_x_model(), use_face_probe=True, face_k=2,
            mode="optimality", max_iter=50, random_seed=0,
        )
        assert res.proved_optimal
        assert res.best_obj == -1.0
        assert res.best_solution["x"] == 0.0
        assert res.best_solution["y"] == 1.0

    def test_feasibility_mode_never_returns_x_fixed_to_one(self):
        res = feasibility_pump(
            _fixed_x_model(), use_face_probe=True, face_k=2,
            max_iter=50, random_seed=0,
        )
        if res.feasible:
            assert res.solution["x"] == 0

    def test_all_integer_vars_fixed_is_a_safe_no_op(self):
        # Every integer variable fixed -> probe_free_positions is empty.
        # Structurally this can never even reach the probe step (z always
        # matches the forced values, so step 3 resolves it immediately,
        # the same way relax()'s own feasibility does) -- so this is
        # really just a no-crash/sane-result check; the meaningful
        # "0 free probe directions picked" coverage is the k_eff clamp
        # down to just {y} in the tests above (face_k=2 requested, only 1
        # of the 2 directions is actually free).
        m = gp.Model()
        m.setParam("OutputFlag", 0)
        x = m.addVar(vtype=GRB.BINARY, name="x")
        x.LB = x.UB = 1.0
        m.setObjective(x, GRB.MINIMIZE)
        m.update()
        res = feasibility_pump(m, use_face_probe=True, face_k=3, max_iter=10)
        assert res.feasible
        assert res.solution["x"] == 1
        assert res.face_probe_cuts == 0
