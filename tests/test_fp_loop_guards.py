"""
Guards and cover invariant for feasibility_pump with cuts:
  - structural/no-good modes reject integer variables outside {0,1};
  - structural mode guarantees every visited point is excluded by some added row.
"""
import pytest
import gurobipy as gp
from gurobipy import GRB

import structural_fp.fp_loop as fp_loop
from structural_fp.cuts import VertexCut
from structural_fp.fp_loop import feasibility_pump, FPResult
from structural_fp.io import (
    make_covering_milp,
    make_random_covering_milp,
    make_fractional_cycle_milp,
)


def _model_with_general_int(ub: float = 5.0, vtype=GRB.INTEGER) -> gp.Model:
    m = gp.Model()
    m.setParam("OutputFlag", 0)
    x = m.addVar(vtype=vtype, lb=0, ub=ub, name="x")
    y = m.addVar(vtype=GRB.BINARY, name="y")
    m.addConstr(x + y >= 1)
    m.setObjective(x + y, GRB.MINIMIZE)
    m.update()
    return m


# ---------------------------------------------------------------------------
# A. binary guard
# ---------------------------------------------------------------------------

class TestBinaryGuard:
    @pytest.mark.parametrize("kwargs", [
        {"use_structural_cuts": True},
        {"use_no_good_cuts": True},
    ])
    def test_rejects_general_integer_in_cut_modes(self, kwargs):
        with pytest.raises(ValueError,
                           match=r"1 integer variable\(s\) have other bounds: x"):
            feasibility_pump(_model_with_general_int(), **kwargs)

    def test_error_message_points_to_plain_fp(self):
        with pytest.raises(ValueError, match="plain FP"):
            feasibility_pump(_model_with_general_int(), use_structural_cuts=True)

    def test_plain_mode_accepts_general_integer(self):
        res = feasibility_pump(_model_with_general_int())
        assert isinstance(res, FPResult)

    def test_integer_with_01_bounds_passes_guard(self):
        m = _model_with_general_int(ub=1.0)
        res = feasibility_pump(m, use_structural_cuts=True)
        assert isinstance(res, FPResult)


# ---------------------------------------------------------------------------
# B. cover invariant
# ---------------------------------------------------------------------------

class TestCoverGuarantee:
    def test_fallback_fires_when_selected_cut_misses_z(self, monkeypatch):
        # Replace select_cuts with one that returns only a VertexCut of a
        # different point, which does not exclude the rejected z = 0.
        def misses_z(cuts, prune=True):
            n = cuts[0].n
            return [VertexCut(z=0b11, n=n)]

        monkeypatch.setattr(fp_loop, "select_cuts", misses_z)
        res = feasibility_pump(
            make_fractional_cycle_milp(), max_iter=5,
            use_structural_cuts=True, debug_check_cover=True,
        )
        assert res.fallback_cuts >= 1

    def test_no_fallback_when_selected_cut_already_covers_z(self, monkeypatch):
        def covers_z(cuts, prune=True):
            return [c for c in cuts if isinstance(c, VertexCut) and c.z == 0]

        monkeypatch.setattr(fp_loop, "select_cuts", covers_z)
        res = feasibility_pump(
            make_fractional_cycle_milp(), max_iter=5,
            use_structural_cuts=True, debug_check_cover=True,
        )
        assert res.fallback_cuts == 0

    @pytest.mark.parametrize("make", [
        lambda: make_covering_milp(n=6),
        lambda: make_covering_milp(n=8),
        lambda: make_covering_milp(n=10),
        lambda: make_random_covering_milp(n=12, m=6, seed=0),
        lambda: make_random_covering_milp(n=16, m=8, seed=2),
        lambda: make_random_covering_milp(n=20, m=10, seed=3),
    ])
    def test_invariant_holds_on_synthetic_instances(self, make):
        # debug_check_cover raises AssertionError if any visited point is uncovered
        res = feasibility_pump(
            make(), max_iter=50, use_structural_cuts=True, debug_check_cover=True,
        )
        assert isinstance(res, FPResult)


# ---------------------------------------------------------------------------
# C. no-good regression (values from experiments/results/before_fix.csv)
# ---------------------------------------------------------------------------

class TestNoGoodRegression:
    """Post-ship review item 7: an external reviewer (Python 3.12.16,
    Gurobi 14.0.0) reported the n=20/m=10/seed=3/max_perturb=10 case here
    returning (9, "feasible") instead of (11, "feasible"). Reproduced this
    exact case under Gurobi 9.5.2, 10.0.3, 11.0.3, and 12.0.3 (the version
    this project actually targets, matching PACE) on this machine, and
    separately under Threads forced to 1/2/4/0: all eight combinations
    gave (11, "feasible") -- no instability found here, and no evidence of
    a real algorithm bug (this instance's LP is degenerate -- multiple
    equally-valid optimal bases exist at several iterations -- so which
    one the simplex/barrier tie-break lands on, and hence the exact cycle
    ->perturbation trajectory and iteration count, is expected to be
    sensitive to solver-internals changes across major Gurobi versions;
    12.0.3 is this project's actual target, both for PACE and here, so
    that is the value this baseline is pinned to). Left unchanged per
    explicit instruction not to loosen a failing assertion without a
    confirmed cause -- none was found beyond this expected, version-tied
    sensitivity."""

    @pytest.mark.parametrize("make, max_perturb, expected_iter, expected_reason", [
        (lambda: make_random_covering_milp(n=16, m=8, seed=2), 0, 2, "cycle"),
        (lambda: make_random_covering_milp(n=16, m=8, seed=2), 10, 5, "feasible"),
        (lambda: make_random_covering_milp(n=20, m=10, seed=3), 0, 2, "cycle"),
        (lambda: make_random_covering_milp(n=20, m=10, seed=3), 10, 11, "feasible"),
        (make_fractional_cycle_milp, 0, 1, "lp_infeasible"),
        (make_fractional_cycle_milp, 10, 1, "lp_infeasible"),
    ])
    def test_matches_before_fix_baseline(self, make, max_perturb, expected_iter, expected_reason):
        res = feasibility_pump(
            make(), max_iter=200, use_no_good_cuts=True,
            max_perturbations=max_perturb, perturb_scale=0.5, random_seed=0,
        )
        assert (res.iterations, res.reason) == (expected_iter, expected_reason)


# ---------------------------------------------------------------------------
# D. relax()-preserving guard (external-review item 5, 2026-12-18)
# ---------------------------------------------------------------------------

class TestRelaxPreservingGuard:
    """
    model.relax() silently drops general constraints (confirmed empirically:
    NumGenConstrs goes 2 -> 0 after relax()), so `_FeasChecker`/projection LP
    -- used by every mode, including plain FP -- would be checking a
    different, more permissive model than the one the caller actually gave.
    feasibility_pump() must reject this loudly instead of silently returning
    a wrong "feasible"/"proved_optimal" verdict.
    """

    def test_rejects_indicator_constraints(self):
        m = gp.Model()
        m.setParam("OutputFlag", 0)
        x = m.addVar(vtype=GRB.BINARY, name="x")
        y = m.addVar(lb=0.0, ub=10.0, name="y")
        m.addGenConstrIndicator(x, True, y >= 5)
        m.addGenConstrIndicator(x, False, y <= 1)
        m.setObjective(-y, GRB.MINIMIZE)
        m.update()
        with pytest.raises(ValueError, match="general constraint"):
            feasibility_pump(m, mode="optimality")

    def test_rejects_sos_constraints(self):
        m = gp.Model()
        m.setParam("OutputFlag", 0)
        x = m.addVar(vtype=GRB.BINARY, name="x")
        y = m.addVar(lb=0.0, ub=10.0, name="y")
        m.addSOS(GRB.SOS_TYPE1, [x, y])
        m.setObjective(x + y, GRB.MINIMIZE)
        m.update()
        with pytest.raises(ValueError, match="SOS constraint"):
            feasibility_pump(m)

    def test_rejects_semi_continuous_variables(self):
        m = gp.Model()
        m.setParam("OutputFlag", 0)
        x = m.addVar(vtype=GRB.BINARY, name="x")
        s = m.addVar(vtype=GRB.SEMICONT, lb=2.0, ub=10.0, name="s")
        m.addConstr(s <= 10 * x)
        m.setObjective(x + s, GRB.MINIMIZE)
        m.update()
        with pytest.raises(ValueError, match="semi-continuous"):
            feasibility_pump(m)

    def test_rejects_quadratic_objective(self):
        # second-review item 5, 2026-12-18: unlike the constructs above,
        # relax() keeps a quadratic objective verbatim rather than dropping
        # it -- but every LinExpr-only call site downstream (_update_cutoff,
        # _FeasChecker.evaluate's getConstant(), ...) still assumes a linear
        # objective and breaks with an opaque AttributeError deep inside
        # gurobipy instead of a clear rejection here. Confirmed via
        # git-stash that pre-fix this raised
        # `AttributeError: 'QuadExpr' object has no attribute 'getConstant'`
        # instead of this ValueError.
        m = gp.Model()
        m.setParam("OutputFlag", 0)
        x = m.addVar(vtype=GRB.BINARY, name="x")
        m.setObjective(x * x, GRB.MINIMIZE)
        m.update()
        with pytest.raises(ValueError, match="quadratic objective"):
            feasibility_pump(m, mode="optimality")

    def test_plain_linear_binary_milp_is_unaffected(self):
        # No false positive: an ordinary model with none of the above must
        # run exactly as before.
        res = feasibility_pump(make_covering_milp(n=8))
        assert res.feasible


# ---------------------------------------------------------------------------
# E. no-good duplicate-row dedup (second-review item 4, 2026-12-18)
# ---------------------------------------------------------------------------

class TestNoGoodNoDuplicateRows:
    """
    The plain (non-face-probe) `elif cut_mode == "nogood":` branch used to
    add a fresh VertexCut(z) every time z was visited, with no row-level
    dedup -- unlike face-probe's own no-good branch, which already checked
    added_row_keys. After a perturbation clears `visited`, the same z can
    come back around and get a second, literally-identical row added to
    the LP: pure bloat (z's first cut already excludes it permanently,
    since rows are never removed) that also inflates cuts_added/
    cuts_by_type.
    """

    def test_revisited_z_after_perturbation_is_not_re_cut(self):
        # Exact repro: confirmed via git-stash that z=(1,0,0,0,0,1,0,0,0,1,
        # 0,0) got an identical VertexCut row added twice (iter 4 and
        # iter 6, after the perturbation at iter 5 cleared `visited`)
        # before this fix.
        added = []
        orig = fp_loop._add_row_to_relax

        def spy(relax, coeffs, rhs, sorted_ivars):
            added.append((tuple(sorted(coeffs.items())), rhs))
            return orig(relax, coeffs, rhs, sorted_ivars)

        fp_loop._add_row_to_relax = spy
        try:
            model = make_random_covering_milp(n=12, m=8, seed=8)
            feasibility_pump(
                model, mode="optimality", use_no_good_cuts=True, use_face_probe=True,
                face_k=2, max_perturbations=5, perturb_scale=1.5,
                random_seed=0, gurobi_seed=0, max_iter=300,
            )
        finally:
            fp_loop._add_row_to_relax = orig
        assert len(added) == len(set(added))


# ---------------------------------------------------------------------------
# F. time_sec populated in feasibility mode too (second-review item 6, 2026-12-18)
# ---------------------------------------------------------------------------

class TestTimeSecPopulatedInFeasibilityMode:
    """
    time_sec used to default to 0.0 (the FPResult dataclass default) on 9
    of the 11 feasibility-mode return paths -- only the two time_limit
    paths bothered to pass `time_sec=_elapsed()` explicitly. Every path
    now sets it, in both modes.
    """

    def test_feasible_reason_has_nonzero_time_sec(self):
        res = feasibility_pump(make_covering_milp(n=8))
        assert res.reason == "feasible"
        assert res.time_sec > 0.0

    def test_max_iter_reason_has_nonzero_time_sec(self):
        res = feasibility_pump(make_fractional_cycle_milp(), max_iter=1)
        assert res.reason == "max_iter"
        assert res.time_sec > 0.0

    def test_cycle_reason_has_nonzero_time_sec(self):
        res = feasibility_pump(
            make_fractional_cycle_milp(), max_iter=200, max_perturbations=0,
        )
        assert res.reason == "cycle"
        assert res.time_sec > 0.0
