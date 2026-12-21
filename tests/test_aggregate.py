"""
Tests for experiments/aggregate.py's pure aggregation functions (no Excel,
no Gurobi -- just plain dicts, so these run fast and test the statistics
directly).
"""
from __future__ import annotations
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
from aggregate import (  # noqa: E402
    shifted_geometric_mean, compute_per_instance, compute_per_method,
    compute_paired_stats, _effective_gap, read_jsonl, append_jsonl, jsonl_path_for,
    dedup_latest,
)


def _row(instance, method, seed, reason="optimal", feasible=True, proved_optimal=True,
         best_obj=10.0, bound=10.0, gap=0.0, time_sec=1.0, iterations=5,
         first_feasible_time=0.5, cut_mode="structural", probe_k=0):
    return dict(
        instance=instance, method=method, seed=seed, cut_mode=cut_mode, probe_k=probe_k,
        reason=reason, feasible=feasible, proved_optimal=proved_optimal,
        best_obj=best_obj, bound=bound, gap=gap, time_sec=time_sec, iterations=iterations,
        first_feasible_time=first_feasible_time,
    )


class TestShiftedGeometricMean:
    def test_empty_is_none(self):
        assert shifted_geometric_mean([]) is None

    def test_all_none_is_none(self):
        assert shifted_geometric_mean([None, None]) is None

    def test_single_value(self):
        assert shifted_geometric_mean([5.0]) == pytest.approx(5.0, abs=1e-9)

    def test_near_zero_values_dont_blow_up(self):
        # plain geometric mean of [1e-9, 1e-9, 100] would be dominated by
        # the tiny values in a way that misrepresents "typical" performance;
        # the shift keeps it sane.
        gm = shifted_geometric_mean([1e-9, 1e-9, 100.0])
        assert gm is not None
        assert 0 < gm < 100


class TestComputePerInstance:
    def test_feasible_and_optimal_rates(self):
        runs = [
            _row("i1", "Struct", 0, proved_optimal=True),
            _row("i1", "Struct", 1, proved_optimal=False, feasible=True, reason="cycle"),
        ]
        out = compute_per_instance(runs)
        assert len(out) == 1
        row = out[0]
        assert row["instance"] == "i1" and row["method"] == "Struct"
        assert row["n_valid_seeds"] == 2
        assert row["feasible_rate"] == 1.0
        assert row["optimal_rate"] == 0.5

    def test_invalid_rows_excluded(self):
        runs = [
            _row("i1", "Struct", 0),
            dict(_row("i1", "Struct", 1), reason="skipped_genint", feasible=False, best_obj=None),
        ]
        out = compute_per_instance(runs)
        assert out[0]["n_valid_seeds"] == 1

    def test_seed_varied_detects_divergence(self):
        same = [_row("i1", "Struct", s, best_obj=10.0, iterations=5) for s in (0, 1)]
        diff = [_row("i2", "Struct", 0, best_obj=10.0), _row("i2", "Struct", 1, best_obj=12.0)]
        out = compute_per_instance(same + diff)
        by_inst = {r["instance"]: r for r in out}
        assert by_inst["i1"]["seed_varied"] is False
        assert by_inst["i2"]["seed_varied"] is True

    def test_single_seed_never_varied(self):
        out = compute_per_instance([_row("i1", "Struct", 0)])
        assert out[0]["seed_varied"] is False


class TestComputePerMethod:
    def test_restricts_to_comparable_instances(self):
        runs = [
            _row("i1", "A", 0), _row("i1", "B", 0),
            _row("i2", "A", 0),  # B has no run on i2 -> i2 not comparable
        ]
        out = compute_per_method(runs)
        by_method = {r["method"]: r for r in out}
        assert by_method["A"]["n_comparable_instances"] == 1
        assert by_method["B"]["n_comparable_instances"] == 1

    def test_majority_vs_average_feasible_count(self):
        runs = [
            _row("i1", "A", 0, feasible=True), _row("i1", "A", 1, feasible=False, reason="cycle",
                                                      proved_optimal=False, best_obj=None, bound=None, gap=None),
            _row("i1", "B", 0, feasible=True), _row("i1", "B", 1, feasible=True),
        ]
        out = compute_per_method(runs)
        by_method = {r["method"]: r for r in out}
        # A: 1/2 seeds feasible -> majority threshold (>=0.5) counts it; avg = 0.5
        assert by_method["A"]["feasible_count_majority"] == 1
        assert by_method["A"]["feasible_count_avg"] == pytest.approx(0.5)
        assert by_method["B"]["feasible_count_majority"] == 1
        assert by_method["B"]["feasible_count_avg"] == pytest.approx(1.0)

    def test_seed_varied_fraction(self):
        runs = [
            _row("i1", "A", 0, best_obj=10.0), _row("i1", "A", 1, best_obj=10.0),  # not varied
            _row("i2", "A", 0, best_obj=10.0), _row("i2", "A", 1, best_obj=12.0),  # varied
        ]
        out = compute_per_method(runs)
        row = next(r for r in out if r["method"] == "A")
        assert row["seed_varied_fraction"] == pytest.approx(0.5)

    def test_par1_uses_time_limit_for_unproved_runs(self):
        runs = [
            _row("i1", "A", 0, proved_optimal=True, time_sec=2.0),
            _row("i1", "A", 1, proved_optimal=False, reason="cycle", time_sec=50.0,
                 best_obj=None, bound=None, gap=None),
        ]
        out_no_limit = compute_per_method(runs)
        assert out_no_limit[0]["time_sec_par1"] is None

        out = compute_per_method(runs, time_limit=100.0)
        row = out[0]
        # PAR1 replaces the unproved run's time (50.0) with the time_limit
        # (100.0) before taking the SGM -- so it must differ from the plain
        # SGM (which uses the raw 2.0/50.0).
        assert row["time_sec_par1"] != pytest.approx(row["time_sec_sgm"])
        assert row["time_sec_par1"] == pytest.approx(shifted_geometric_mean([2.0, 100.0]))

    def test_sgm_proved_restricts_to_proved_runs(self):
        runs = [
            _row("i1", "A", 0, proved_optimal=True, time_sec=2.0),
            _row("i1", "A", 1, proved_optimal=False, reason="cycle", time_sec=50.0,
                 best_obj=None, bound=None, gap=None),
        ]
        out = compute_per_method(runs)
        row = out[0]
        assert row["time_sec_sgm_proved"] == pytest.approx(shifted_geometric_mean([2.0]))

    def test_gap_mean_unproved_only_averages_failed_runs(self):
        runs = [
            _row("i1", "A", 0, proved_optimal=True, gap=0.0),
            _row("i1", "A", 1, proved_optimal=False, reason="cycle", gap=0.3),
        ]
        out = compute_per_method(runs)
        row = out[0]
        assert row["gap_mean_unproved"] == pytest.approx(0.3)
        assert row["gap_mean"] == pytest.approx(0.15)


class TestEffectiveGap:
    def test_uses_real_gap_when_present(self):
        assert _effective_gap(_row("i1", "A", 0, gap=0.42)) == pytest.approx(0.42)

    def test_defaults_to_one_for_valid_run_without_incumbent(self):
        row = _row("i1", "A", 0, reason="cycle", proved_optimal=False, feasible=False,
                    best_obj=None, bound=None, gap=None)
        assert _effective_gap(row) == 1.0

    def test_none_for_proven_infeasible(self):
        row = _row("i1", "A", 0, reason="infeasible", feasible=False,
                    best_obj=None, bound=None, gap=None)
        assert _effective_gap(row) is None

    def test_none_for_unbounded_relaxation(self):
        row = _row("i1", "A", 0, reason="unbounded_relaxation", feasible=False,
                    proved_optimal=False, best_obj=None, bound=None, gap=None)
        assert _effective_gap(row) is None

    def test_none_for_invalid_row(self):
        row = _row("i1", "A", 0, reason="skipped_genint", feasible=False,
                    proved_optimal=False, best_obj=None, bound=None, gap=None)
        assert _effective_gap(row) is None


class TestSeedVariedExcludesTimeLimit:
    def test_time_limit_rows_excluded_from_comparison(self):
        # Both seeds timed out with slightly different iteration counts
        # (expected Gurobi-seed noise) but the same reason/best_obj/
        # proved_optimal -- must NOT count as seed_varied once time_limit
        # rows are excluded from the comparison per M13.1.
        runs = [
            _row("i1", "A", 0, reason="time_limit", proved_optimal=False,
                 best_obj=None, bound=5.0, gap=None, iterations=174),
            _row("i1", "A", 1, reason="time_limit", proved_optimal=False,
                 best_obj=None, bound=5.0, gap=None, iterations=181),
        ]
        out = compute_per_instance(runs)
        assert out[0]["seed_varied"] is False

    def test_best_obj_rounded_before_comparison(self):
        runs = [
            _row("i1", "A", 0, best_obj=10.0000001),
            _row("i1", "A", 1, best_obj=10.0000002),
        ]
        out = compute_per_instance(runs)
        assert out[0]["seed_varied"] is False

    def test_real_divergence_still_detected(self):
        runs = [
            _row("i1", "A", 0, reason="optimal", proved_optimal=True, best_obj=10.0),
            _row("i1", "A", 1, reason="cycle", proved_optimal=False, best_obj=None,
                 bound=None, gap=None),
        ]
        out = compute_per_instance(runs)
        assert out[0]["seed_varied"] is True


class TestComputePairedStats:
    def test_identical_methods_are_all_ties_with_p_one(self):
        runs = [
            _row("i1", "Struct", 0, time_sec=3.0), _row("i1", "Struct", 1, time_sec=3.0),
            _row("i1", "NoGood", 0, time_sec=3.0), _row("i1", "NoGood", 1, time_sec=3.0),
        ]
        out = compute_paired_stats(runs)
        row = next(r for r in out if (r["method_a"], r["method_b"]) == ("Struct", "NoGood"))
        assert row["wins"] == 0 and row["losses"] == 0 and row["ties"] == 1
        assert row["wilcoxon_p"] == pytest.approx(1.0)

    def test_higher_optimal_rate_wins(self):
        runs = [
            _row("i1", "Struct", 0, proved_optimal=True),
            _row("i1", "NoGood", 0, proved_optimal=False, reason="cycle",
                 best_obj=None, bound=None, gap=None),
        ]
        out = compute_paired_stats(runs)
        row = next(r for r in out if (r["method_a"], r["method_b"]) == ("Struct", "NoGood"))
        assert row["wins"] == 1 and row["losses"] == 0 and row["ties"] == 0

    def test_tie_on_optimal_rate_breaks_on_median_time(self):
        runs = [
            _row("i1", "Struct", 0, proved_optimal=True, time_sec=1.0),
            _row("i1", "NoGood", 0, proved_optimal=True, time_sec=5.0),
        ]
        out = compute_paired_stats(runs)
        row = next(r for r in out if (r["method_a"], r["method_b"]) == ("Struct", "NoGood"))
        assert row["wins"] == 1 and row["losses"] == 0  # Struct faster -> wins

    def test_unpaired_methods_report_none(self):
        # Struct+P2 vs NoGood+P2 never run in this batch -> no instances to
        # compare, no crash.
        runs = [_row("i1", "Struct", 0), _row("i1", "NoGood", 0)]
        out = compute_paired_stats(runs)
        row = next(r for r in out if (r["method_a"], r["method_b"]) == ("Struct+P2", "NoGood+P2"))
        assert row["n_instances_compared"] == 0
        assert row["wilcoxon_p"] is None


class TestDedupLatest:
    """
    dedup_latest() is what makes a --retry-failed rerun safe: the retry is
    appended as a new JSONL line rather than overwriting the stale
    error/timeout row (append-only), so the same (instance, method, seed)
    key can appear twice -- the aggregation functions must only ever see
    the last (most recent) one.
    """

    def test_keeps_last_row_for_duplicate_key(self):
        stale = _row("i1", "A", 0, reason="error", feasible=False, proved_optimal=False, best_obj=None)
        retried = _row("i1", "A", 0, reason="optimal", best_obj=7.0)
        result = dedup_latest([stale, retried])
        assert len(result) == 1
        assert result[0] is retried

    def test_no_duplicates_is_a_no_op(self):
        rows = [_row("i1", "A", 0), _row("i1", "A", 1), _row("i2", "A", 0)]
        result = dedup_latest(rows)
        assert len(result) == 3
        assert result == rows

    def test_different_methods_or_instances_are_not_merged(self):
        rows = [_row("i1", "A", 0), _row("i1", "B", 0), _row("i2", "A", 0)]
        result = dedup_latest(rows)
        assert len(result) == 3


class TestJsonlStorage:
    def test_jsonl_path_for_appends_suffix(self):
        assert jsonl_path_for(Path("/tmp/foo.xlsx")) == Path("/tmp/foo.xlsx.jsonl")

    def test_append_and_read_roundtrip(self, tmp_path):
        path = tmp_path / "out.xlsx.jsonl"
        append_jsonl(path, {"instance": "i1", "method": "A", "seed": 0})
        append_jsonl(path, {"instance": "i1", "method": "A", "seed": 1})
        rows = read_jsonl(path)
        assert len(rows) == 2
        assert rows[0]["seed"] == 0 and rows[1]["seed"] == 1

    def test_missing_file_reads_as_empty(self, tmp_path):
        assert read_jsonl(tmp_path / "nope.jsonl") == []

    def test_corrupt_last_line_is_skipped_not_fatal(self, tmp_path):
        path = tmp_path / "out.xlsx.jsonl"
        append_jsonl(path, {"instance": "i1", "method": "A", "seed": 0})
        with open(path, "a") as f:
            f.write('{"instance": "i1", "method": "A", "seed": 1,\n')  # truncated/corrupt
        rows = read_jsonl(path)
        assert len(rows) == 1

    def test_append_after_non_newline_terminated_truncated_line_still_recovers(self, tmp_path):
        # second-review item 7, 2026-12-18: a crash mid-write (run_matrix.py
        # killed between the json.dumps()+"\n" write() call and its flush())
        # can leave the file's last line with no trailing newline at all.
        # Appending in plain "a" mode would then start writing right after
        # that truncated line's last byte, merging this run's own
        # (perfectly valid) new row into the same unparseable garbage line
        # -- silently losing it too, not just the already-corrupt one.
        path = tmp_path / "out.xlsx.jsonl"
        path.write_text('{"instance": "i1", "method": "A", "se')  # no trailing newline
        append_jsonl(path, {"instance": "i2", "method": "B", "seed": 1})
        rows = read_jsonl(path)
        assert len(rows) == 1
        assert rows[0] == {"instance": "i2", "method": "B", "seed": 1}


class TestFeasibilityRemarkAndDuration:
    """Pure helpers behind rebuild_feasibility_workbook() (M18) -- no
    Excel/openpyxl needed for these two."""

    def test_format_duration_matches_old_results_logger_style(self):
        from aggregate import _format_duration
        assert _format_duration(75.4) == "1m 15.40s"
        assert _format_duration(None) == ""

    @pytest.mark.parametrize("reason,perturbations,expected_substr", [
        ("feasible", 0, ""),
        ("feasible", 3, "perturbation"),
        ("cycle", 0, "cycle"),
        ("max_iter", 0, "max iterations"),
        ("lp_infeasible", 0, "infeasible"),
        ("time_limit", 0, "time limit"),
        ("skipped_genint", 0, "general integer"),
        ("error", 0, "error"),
        ("timeout", 0, "watchdog"),
    ])
    def test_remark_covers_every_reason(self, reason, perturbations, expected_substr):
        from aggregate import _feasibility_remark
        row = {"reason": reason, "perturbations": perturbations}
        if expected_substr:
            assert expected_substr in _feasibility_remark(row)
        else:
            assert _feasibility_remark(row) == ""

    def test_remark_appends_error_note(self):
        from aggregate import _feasibility_remark
        row = {"reason": "error", "perturbations": 0, "error_note": "boom"}
        remark = _feasibility_remark(row)
        assert "error" in remark and "boom" in remark

    def test_remark_notes_partial_results_from_checkpoint(self):
        from aggregate import _feasibility_remark
        row = {"reason": "timeout", "perturbations": 0, "partial": True}
        remark = _feasibility_remark(row)
        assert "checkpoint" in remark
        assert "did not finish normally" in remark

    def test_remark_no_partial_note_for_a_normal_completion(self):
        from aggregate import _feasibility_remark
        row = {"reason": "feasible", "perturbations": 0, "partial": False}
        assert "checkpoint" not in _feasibility_remark(row)


class TestFeasibilityRemarkCutTypes:
    """Post-ship review round 3, item 1: the Feasibility Excel's Remark
    column used to drop cuts_by_type/face_probe_cuts/probe_vertex_cuts/
    fallback_cuts entirely -- an outright omission from the M13 rewrite
    of the pre-M13 test_minlplib_perturb.py's own fmt_cuts() wording, not
    an intentional change. Restores the same "cut types: X=n, Y=m
    [face_probe=k]" wording, generalized to read whatever keys
    cuts_by_type actually has (new cut types need no new code here) and
    extended with probe_vertex_cuts/fallback_cuts alongside face_probe_cuts."""

    def test_single_cut_type(self):
        from aggregate import _feasibility_remark
        row = {"reason": "feasible", "perturbations": 0, "cuts_by_type": {"VertexCut": 24}}
        assert _feasibility_remark(row) == "cut types: Vertex=24"

    def test_multiple_cut_types_sorted_alphabetically(self):
        from aggregate import _feasibility_remark
        row = {"reason": "feasible", "perturbations": 3,
               "cuts_by_type": {"EdgeCut": 47, "SquareCut": 4, "StarCut": 26, "VertexCut": 47}}
        remark = _feasibility_remark(row)
        assert remark == "cycle occurred, avoided via perturbation; cut types: Edge=47, Square=4, Star=26, Vertex=47"

    def test_face_probe_cuts_appended_in_brackets(self):
        from aggregate import _feasibility_remark
        row = {"reason": "feasible", "perturbations": 0,
               "cuts_by_type": {"CubeCut": 26, "EdgeCut": 4, "SquareCut": 2, "StarCut": 24},
               "face_probe_cuts": 12}
        assert _feasibility_remark(row) == "cut types: Cube=26, Edge=4, Square=2, Star=24 [face_probe=12]"

    def test_face_probe_and_fallback_cuts_both_appended(self):
        from aggregate import _feasibility_remark
        row = {"reason": "feasible", "perturbations": 0,
               "cuts_by_type": {"CubeCut": 12, "EdgeCut": 5, "VertexCut": 8},
               "face_probe_cuts": 7, "fallback_cuts": 2}
        assert _feasibility_remark(row) == "cut types: Cube=12, Edge=5, Vertex=8 [face_probe=7, fallback=2]"

    def test_probe_vertex_cuts_appended(self):
        from aggregate import _feasibility_remark
        row = {"reason": "feasible", "perturbations": 0,
               "cuts_by_type": {"VertexCut": 105}, "probe_vertex_cuts": 84}
        assert _feasibility_remark(row) == "cut types: Vertex=105 [probe_vertex=84]"

    def test_zero_valued_extra_stats_not_mentioned(self):
        from aggregate import _feasibility_remark
        row = {"reason": "feasible", "perturbations": 0,
               "cuts_by_type": {"VertexCut": 3},
               "face_probe_cuts": 0, "probe_vertex_cuts": 0, "fallback_cuts": 0}
        assert _feasibility_remark(row) == "cut types: Vertex=3"

    def test_no_cuts_adds_nothing_plain_method(self):
        from aggregate import _feasibility_remark
        row = {"reason": "feasible", "perturbations": 0, "cuts_by_type": {}}
        assert _feasibility_remark(row) == ""

    def test_missing_checkpoint_stats_never_fabricated(self):
        """A killed row with no checkpoint to recover from has
        cuts_by_type=None -- must not be rendered as "cut types: none" or
        any other fabricated placeholder."""
        from aggregate import _feasibility_remark
        row = {"reason": "timeout", "perturbations": None, "cuts_by_type": None}
        remark = _feasibility_remark(row)
        assert "cut types" not in remark
        assert "none" not in remark.lower()

    def test_cut_types_present_for_time_limit_reason(self):
        from aggregate import _feasibility_remark
        row = {"reason": "time_limit", "perturbations": 0, "cuts_by_type": {"VertexCut": 42}}
        remark = _feasibility_remark(row)
        assert "stopped due to time limit" in remark
        assert "cut types: Vertex=42" in remark

    def test_cut_types_present_for_cycle_reason(self):
        from aggregate import _feasibility_remark
        row = {"reason": "cycle", "perturbations": 0, "cuts_by_type": {"VertexCut": 10}}
        remark = _feasibility_remark(row)
        assert "cycle occurred and unresolved" in remark
        assert "cut types: Vertex=10" in remark

    def test_cut_types_present_alongside_partial_checkpoint_note(self):
        """External kill + checkpoint recovery: both the partial note and
        the recovered cut stats must survive together."""
        from aggregate import _feasibility_remark
        row = {"reason": "timeout", "perturbations": 1, "partial": True,
               "cuts_by_type": {"EdgeCut": 3}}
        remark = _feasibility_remark(row)
        assert "stats recovered from checkpoint" in remark
        assert "cut types: Edge=3" in remark

    def test_skipped_genint_remark_includes_actual_count_when_available(self):
        """Post-ship review round 3, item 5: the old run_all_benchmarks.py/
        log_skipped() wording named the actual count ("3 general integer
        variable(s) (not 0/1)"); the M13 rewrite's generic text dropped it.
        _run_matrix_worker.py now puts the count in error_note."""
        from aggregate import _feasibility_remark
        row = {"reason": "skipped_genint", "perturbations": 0,
               "error_note": "3 general integer variable(s) (not 0/1)"}
        remark = _feasibility_remark(row)
        assert remark == "3 general integer variable(s) (not 0/1) -- cut mode not run, plain only"

    def test_skipped_genint_remark_falls_back_without_count(self):
        """A row written before this field existed must still get a
        sensible remark, not a crash or a fabricated count."""
        from aggregate import _feasibility_remark
        row = {"reason": "skipped_genint", "perturbations": 0}
        assert "general integer" in _feasibility_remark(row)
        assert "cut mode not run" in _feasibility_remark(row)

    def test_new_cut_type_reflected_automatically(self):
        """No hardcoded cut-type list -- any key cuts_by_type happens to
        carry shows up, so a future new cut class needs no change here."""
        from aggregate import _feasibility_remark
        row = {"reason": "feasible", "perturbations": 0,
               "cuts_by_type": {"HypotheticalFutureCut": 5}}
        assert _feasibility_remark(row) == "cut types: HypotheticalFuture=5"


class TestRebuildFeasibilityWorkbook:
    def test_single_sheet_with_old_style_columns_plus_timing(self, tmp_path):
        openpyxl = pytest.importorskip("openpyxl")
        from aggregate import rebuild_feasibility_workbook, jsonl_path_for

        out_path = tmp_path / "feas.xlsx"
        append_jsonl(jsonl_path_for(out_path), dict(
            instance="i1", method="Plain", seed=0, type="IP",
            iterations=10, cuts_added=0, perturbations=2, reason="feasible",
            time_sec=1.5, time_pump_sec=1.2, time_face_probe_sec=0.0,
            time_structure_detect_sec=0.0, time_cut_insert_sec=0.0,
            mode="feasibility",
        ))
        rebuild_feasibility_workbook(out_path)

        wb = openpyxl.load_workbook(out_path)
        assert wb.sheetnames == ["Benchmark Results"]
        rows = list(wb["Benchmark Results"].iter_rows(values_only=True))
        headers = rows[0]
        assert headers == (
            "Instance", "Type", "Method", "Seed", "FP_Seed", "Gurobi_Seed",
            "Iterations", "Cuts Added", "Perturbations", "Result", "Time", "Remark",
            "time_sec", "time_pump_sec", "time_face_probe_sec",
            "time_structure_detect_sec", "time_cut_insert_sec",
            "time_wall_sec", "partial",
        )
        data = dict(zip(headers, rows[1]))
        assert data["Instance"] == "i1"
        assert data["Result"] == "feasible"
        assert data["time_sec"] == 1.5
        # optimality-only concepts must not leak in
        assert "proved_optimal" not in headers and "best_obj" not in headers and "gap" not in headers

    def test_retry_dedups_to_latest_row_per_key(self, tmp_path):
        openpyxl = pytest.importorskip("openpyxl")
        from aggregate import rebuild_feasibility_workbook, jsonl_path_for

        out_path = tmp_path / "feas.xlsx"
        jsonl_path = jsonl_path_for(out_path)
        append_jsonl(jsonl_path, dict(
            instance="i1", method="Plain", seed=0, type="IP",
            iterations=0, cuts_added=0, perturbations=0, reason="timeout",
            time_sec=300.0, time_pump_sec=0.0, time_face_probe_sec=0.0,
            time_structure_detect_sec=0.0, time_cut_insert_sec=0.0, mode="feasibility",
        ))
        append_jsonl(jsonl_path, dict(
            instance="i1", method="Plain", seed=0, type="IP",
            iterations=5, cuts_added=0, perturbations=0, reason="feasible",
            time_sec=2.0, time_pump_sec=1.0, time_face_probe_sec=0.0,
            time_structure_detect_sec=0.0, time_cut_insert_sec=0.0, mode="feasibility",
        ))
        rebuild_feasibility_workbook(out_path)

        wb = openpyxl.load_workbook(out_path)
        rows = list(wb["Benchmark Results"].iter_rows(values_only=True))
        assert len(rows) == 2  # header + the one deduped row
        headers = rows[0]
        data = dict(zip(headers, rows[1]))
        assert data["Result"] == "feasible"
