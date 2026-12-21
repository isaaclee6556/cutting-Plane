"""
Tests for experiments/methods.py (M13 method registry).

Keep in tests/ (not experiments/) so `python -m pytest` from the project
root exercises it like everything else -- experiments/methods.py has no
Gurobi-batch/Excel side effects, just a dict and a translation function.
"""
from __future__ import annotations
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
from methods import METHODS, METHOD_ORDER, COMMON, fp_kwargs, resolve_seeds  # noqa: E402

from structural_fp.fp_loop import feasibility_pump, FPResult
from structural_fp.io import make_random_covering_milp


class TestRegistryContents:
    def test_plain_p2_was_removed(self):
        assert "Plain+P2" not in METHODS

    def test_nine_methods(self):
        assert len(METHODS) == 9
        assert METHOD_ORDER == list(METHODS.keys())

    @pytest.mark.parametrize("name", list(METHODS.keys()))
    def test_every_method_has_cut_mode_and_probe_k(self, name):
        spec = METHODS[name]
        assert spec["cut_mode"] in ("none", "nogood", "structural")
        assert spec["probe_k"] >= 0

    def test_common_runs_in_optimality_mode(self):
        assert COMMON["mode"] == "optimality"


class TestFpKwargsTranslation:
    def test_unknown_method_raises(self):
        with pytest.raises(KeyError):
            fp_kwargs("NotAMethod")

    @pytest.mark.parametrize("name,expect_structural,expect_nogood,expect_probe,expect_k", [
        ("Plain", False, False, False, None),
        ("NoGood", False, True, False, None),
        ("NoGood+P3", False, True, True, 3),
        ("Struct", True, False, False, None),
        ("Struct+P4", True, False, True, 4),
    ])
    def test_flags_match_spec(self, name, expect_structural, expect_nogood, expect_probe, expect_k):
        kwargs = fp_kwargs(name)
        assert kwargs["use_structural_cuts"] == expect_structural
        assert kwargs["use_no_good_cuts"] == expect_nogood
        assert kwargs.get("use_face_probe", False) == expect_probe
        if expect_probe:
            assert kwargs["face_k"] == expect_k

    def test_overrides_win(self):
        kwargs = fp_kwargs("Struct+P3", max_iter=10, random_seed=7)
        assert kwargs["max_iter"] == 10
        assert kwargs["random_seed"] == 7
        assert kwargs["mode"] == "optimality"  # still inherited from COMMON


class TestResolveSeeds:
    """M21 seed redesign: feasibility mode's --seeds now means the FP
    perturbation seed (Gurobi Seed fixed at 0); optimality mode is
    unchanged (FP seed fixed at 42, Gurobi Seed = --seeds iff
    use_gurobi_seed)."""

    @pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
    def test_feasibility_mode_seed_is_fp_seed_gurobi_fixed_at_zero(self, seed):
        fp_seed, gurobi_seed = resolve_seeds("feasibility", seed)
        assert fp_seed == seed
        assert gurobi_seed == 0

    def test_feasibility_mode_ignores_use_gurobi_seed_flag(self):
        # Gurobi Seed is always 0 in feasibility mode, regardless of the
        # --gurobi-seed/--no-gurobi-seed flag (that flag is an
        # optimality-mode-only knob).
        assert resolve_seeds("feasibility", 3, use_gurobi_seed=True) == (3, 0)
        assert resolve_seeds("feasibility", 3, use_gurobi_seed=False) == (3, 0)

    @pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
    def test_optimality_mode_unchanged_fp_seed_fixed_gurobi_varies(self, seed):
        fp_seed, gurobi_seed = resolve_seeds("optimality", seed, use_gurobi_seed=True)
        assert fp_seed == 42
        assert gurobi_seed == seed

    def test_optimality_mode_no_gurobi_seed_leaves_it_none(self):
        fp_seed, gurobi_seed = resolve_seeds("optimality", 2, use_gurobi_seed=False)
        assert fp_seed == 42
        assert gurobi_seed is None

    def test_same_seed_pairing_applied_identically_across_all_9_methods(self):
        # Fair paired comparison (research goal, section 1): for a fixed
        # seed index, every method must receive the exact same (fp_seed,
        # gurobi_seed) pair in feasibility mode.
        pairs = {resolve_seeds("feasibility", 2) for _ in METHOD_ORDER}
        assert pairs == {(2, 0)}


class TestEveryMethodActuallyRuns:
    @pytest.mark.parametrize("name", list(METHODS.keys()))
    def test_runs_without_crashing(self, name):
        model = make_random_covering_milp(n=14, m=9, seed=4)
        kwargs = fp_kwargs(name, max_iter=100, max_perturbations=5, random_seed=0)
        res = feasibility_pump(model, **kwargs)
        assert isinstance(res, FPResult)
        assert res.mode == "optimality"
