"""
Tests for per-phase timing instrumentation on FPResult (M15).

Goal: on a slow/timed-out large instance, be able to tell which phase ate
the time. Each bucket should be nonzero exactly when its code path actually
runs for the given cut_mode/probe_k combination, and zero otherwise -- that
(not any specific magnitude) is what these tests check.
"""
from structural_fp.fp_loop import feasibility_pump
from structural_fp.io import make_covering_milp, make_random_covering_milp


def _hard_instance():
    # make_covering_milp(n=8) is solved by the very first LP rounding (1
    # iteration, no cuts ever inserted) -- too trivial to exercise
    # detect/cut_insert/face_probe/bound at all. This one needs several
    # pump iterations before a feasible point is found.
    return make_random_covering_milp(n=30, m=20, seed=3)


def _buckets(res):
    return (
        res.time_pump_sec,
        res.time_face_probe_sec,
        res.time_structure_detect_sec,
        res.time_cut_insert_sec,
        res.time_bound_sec,
    )


class TestPlainMode:
    def test_only_pump_bucket_is_nonzero(self):
        res = feasibility_pump(make_covering_milp(n=8))
        assert res.time_pump_sec > 0
        assert res.time_face_probe_sec == 0
        assert res.time_structure_detect_sec == 0
        assert res.time_cut_insert_sec == 0
        assert res.time_bound_sec == 0


class TestNoGoodMode:
    def test_pump_and_cut_insert_nonzero_no_detect(self):
        res = feasibility_pump(_hard_instance(), use_no_good_cuts=True,
                                max_perturbations=5, random_seed=1)
        assert res.cuts_added > 0
        assert res.time_pump_sec > 0
        assert res.time_structure_detect_sec == 0
        assert res.time_face_probe_sec == 0
        assert res.time_cut_insert_sec > 0


class TestStructuralMode:
    def test_pump_detect_and_cut_insert_nonzero(self):
        res = feasibility_pump(_hard_instance(), use_structural_cuts=True,
                                max_perturbations=5, random_seed=1)
        assert res.time_pump_sec > 0
        assert res.time_structure_detect_sec > 0
        assert res.time_cut_insert_sec > 0
        assert res.time_face_probe_sec == 0


class TestFaceProbe:
    def test_probe_bucket_nonzero_under_structural(self):
        res = feasibility_pump(_hard_instance(), use_structural_cuts=True,
                                use_face_probe=True, face_k=3,
                                max_perturbations=5, random_seed=1)
        assert res.time_face_probe_sec > 0
        assert res.time_structure_detect_sec > 0
        assert res.time_cut_insert_sec > 0

    def test_probe_bucket_nonzero_under_nogood_no_detect(self):
        res = feasibility_pump(_hard_instance(), use_no_good_cuts=True,
                                use_face_probe=True, face_k=3,
                                max_perturbations=5, random_seed=1)
        assert res.time_face_probe_sec > 0
        assert res.time_structure_detect_sec == 0

    def test_probe_alone_adds_no_cut_insert_or_detect_time(self):
        # cut_mode="none": probing only moves what's returned/tracked, no
        # cuts and no StructureIndex use at all (see fp_loop.py step 5).
        res = feasibility_pump(_hard_instance(),
                                use_face_probe=True, face_k=3,
                                max_perturbations=5, random_seed=1)
        assert res.time_face_probe_sec > 0
        assert res.time_structure_detect_sec == 0
        assert res.time_cut_insert_sec == 0


class TestOptimalityMode:
    def test_bound_bucket_nonzero_when_loop_runs(self):
        res = feasibility_pump(_hard_instance(), use_structural_cuts=True,
                                mode="optimality", max_iter=30,
                                max_perturbations=10, random_seed=1)
        assert res.iterations > 0
        assert res.time_bound_sec > 0
        assert res.time_pump_sec > 0


class TestBucketsAreNonNegative:
    def test_every_bucket_is_non_negative(self):
        res = feasibility_pump(_hard_instance(), use_structural_cuts=True,
                                use_face_probe=True, face_k=2,
                                max_perturbations=5, random_seed=1)
        assert all(b >= 0 for b in _buckets(res))
